import { describe, expect, it } from "vitest";
import {
  CATEGORY_OFF,
  CATEGORY_PINNED,
  CATEGORY_ROLL,
  categoryState,
  editStep,
  emptyBuild,
  isOptionPinned,
  isStepPinned,
  normalizeBuild,
  reducePromptBuild,
  setCategoryState,
  setStepPinned,
  setVariantPinned,
  stepText,
  toggleOption,
  toggleOptionPin,
} from "./buildState.js";
import { isOptionAvailable, PROMPT_BUILDER_CATALOG, resolvePromptBuilderCatalog, SUBJECT_VARIANTS } from "./catalog.js";
import { activeConflicts } from "./exclusions.js";
import {
  canGoBack,
  canGoForward,
  createRng,
  emptyRollHistory,
  historyPosition,
  moveInHistory,
  recordRoll,
  restoreSnapshot,
  rollableVariants,
  rollBuild,
  rollBuildDetailed,
  rollMaxOf,
  rollSnapshot,
} from "./roulette.js";

const real = PROMPT_BUILDER_CATALOG;

const option = (id, phrase) => ({ id, title: id, phrase, tag: id });
const wording = (phrase) => ({ phrase, tag: phrase });
const variantOption = (id, variants) => ({ id, title: id, variants });
const small = resolvePromptBuilderCatalog({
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
          options: [
            variantOption("young", { man: wording("a young man"), woman: wording("a young woman"), person: wording("a young adult") }),
            variantOption("old", { man: wording("an old man"), woman: wording("an old woman"), person: wording("an old person") }),
          ],
        },
        {
          id: "hair",
          title: "Hair",
          selection: "single",
          subjectVariants: true,
          options: [
            variantOption("curly", { man: wording("curly hair"), woman: wording("curly hair"), person: wording("curly hair") }),
            variantOption("bald", { man: wording("a shaved head"), woman: wording("a shaved head"), person: wording("a shaved head") }),
          ],
        },
        { id: "colour", title: "Hair colour", selection: "single", options: [option("red", "red hair"), option("black", "black hair")] },
        {
          id: "beard",
          title: "Facial hair",
          selection: "single",
          subjectVariants: true,
          options: [variantOption("full-beard", { man: wording("a full beard"), person: wording("a full beard") })],
        },
      ],
    },
    {
      id: "clothing",
      title: "Clothing",
      categories: [
        { id: "extras", title: "Accessories", selection: "multiple", options: ["hat", "scarf", "watch", "ring", "belt"].map((id) => option(id, `a ${id}`)) },
      ],
    },
    {
      id: "environment",
      title: "Environment",
      categories: [
        { id: "setting", title: "Setting", selection: "single", options: [option("beach", "on a beach"), option("forest", "in a forest")] },
        { id: "weather", title: "Weather", selection: "single", options: [option("snow", "in snowfall"), option("clear", "under a clear sky")] },
      ],
    },
  ],
  exclusions: [{ option: "bald", category: "colour" }, { options: ["beach", "snow"] }],
}, { styleGroups: [], appearanceEntries: [] });

function pick(build, catalog, ...picks) {
  return picks.reduce((state, [categoryId, optionId]) => toggleOption(state, catalog, categoryId, optionId), build);
}

function everyPickAvailable(build, catalog) {
  return Object.entries(build.selections).every(([categoryId, ids]) =>
    ids.every((id) => isOptionAvailable(catalog, build.variant, categoryId, id)));
}

function stepTexts(build, catalog) {
  return Object.fromEntries(catalog.steps.map((step) => [step.id, stepText(build, catalog, step.id)]));
}

describe("Roulette random source (SW-7476)", () => {
  it("createRng gives the same [0, 1) sequence for the same seed and a different one for another", () => {
    const draw = (seed) => Array.from({ length: 50 }, createRng(seed));
    expect(draw(7)).toEqual(draw(7));
    expect(draw("pinned character")).toEqual(draw("pinned character"));
    expect(draw(7)).not.toEqual(draw(8));
    expect(draw(7).every((value) => value >= 0 && value < 1)).toBe(true);
  });

  it("rollMaxOf reads a declared rollMax and defaults to 1 for single-select and 2 for multi-select", () => {
    expect(rollMaxOf({ selection: "single" })).toBe(1);
    expect(rollMaxOf({ selection: "single", rollMax: 4 })).toBe(1);
    expect(rollMaxOf({ selection: "multiple" })).toBe(2);
    expect(rollMaxOf({ selection: "multiple", rollMax: 4 })).toBe(4);
    expect(rollMaxOf({ selection: "multiple", rollMax: 0 })).toBe(0);
    expect(rollMaxOf({ selection: "multiple", rollMax: -1 })).toBe(2);
    expect(rollMaxOf({ selection: "multiple", rollMax: "3" })).toBe(2);
  });
});

describe("rollBuild (SW-7476)", () => {
  it("is pure: the same build, catalog and seed give the same roll, and the input is untouched", () => {
    const build = setVariantPinned(pick(emptyBuild("woman"), real, ["environment-setting", real.stepById.get("environment").categories[0].options[0].id]), true);
    const before = JSON.stringify(build);
    const first = rollBuild(build, real, createRng(42));
    expect(rollBuild(build, real, createRng(42))).toEqual(first);
    expect(JSON.stringify(build)).toBe(before);
    expect(rollBuild(build, real, createRng(43))).not.toEqual(first);
  });

  it("AC1: with Subject and Environment pinned, 20 rolls keep their text, vary another step, keep Off empty and leave the edited step alone", () => {
    const rng = createRng(2026);
    let build = rollBuild(emptyBuild("woman"), real, rng);
    build = setStepPinned(build, real, "subject", true);
    build = setStepPinned(build, real, "environment", true);
    build = setCategoryState(build, real, "camera-film", CATEGORY_OFF);
    build = setCategoryState(build, real, "style-anime", CATEGORY_OFF);
    build = editStep(build, "pose", "standing on one leg, laughing");
    const poseSelections = Object.fromEntries(real.stepById.get("pose").categories.map((category) => [category.id, build.selections[category.id]]));
    const pinnedTexts = { subject: stepText(build, real, "subject"), environment: stepText(build, real, "environment") };
    expect(pinnedTexts.subject).not.toBe("");
    expect(pinnedTexts.environment).not.toBe("");
    const roulette = build.roulette;
    const otherTexts = { clothing: new Set(), style: new Set(), "camera-light": new Set() };
    for (let roll = 0; roll < 20; roll += 1) {
      build = rollBuild(build, real, rng);
      expect(stepText(build, real, "subject")).toBe(pinnedTexts.subject);
      expect(stepText(build, real, "environment")).toBe(pinnedTexts.environment);
      expect(build.selections["camera-film"]).toBeUndefined();
      expect(build.selections["style-anime"]).toBeUndefined();
      expect(stepText(build, real, "pose")).toBe("standing on one leg, laughing");
      for (const [categoryId, ids] of Object.entries(poseSelections)) expect(build.selections[categoryId]).toEqual(ids);
      expect(build.roulette).toEqual(roulette);
      expect(activeConflicts(build, real)).toEqual([]);
      for (const stepId of Object.keys(otherTexts)) otherTexts[stepId].add(stepText(build, real, stepId));
    }
    expect(Math.max(...Object.values(otherTexts).map((texts) => texts.size))).toBeGreaterThan(1);
  });

  it("AC2: across many seeds and random pins, no roll yields an excluded combination or an option its variant lacks", () => {
    const variantsSeen = new Set();
    for (let seed = 1; seed <= 300; seed += 1) {
      const rng = createRng(seed);
      const choose = (items) => items[Math.floor(rng() * items.length)];
      let build = rollBuild(emptyBuild(choose(SUBJECT_VARIANTS)), real, rng);
      for (const category of real.categoryById.values()) {
        const roll = rng();
        if (roll < 0.15) build = setCategoryState(build, real, category.id, CATEGORY_PINNED);
        else if (roll < 0.25) build = setCategoryState(build, real, category.id, CATEGORY_OFF);
        else if (roll < 0.4 && build.selections[category.id]) build = toggleOptionPin(build, real, category.id, build.selections[category.id][0]);
      }
      if (rng() < 0.3) build = setVariantPinned(build, true);
      if (rng() < 0.2) build = editStep(build, choose(real.steps).id, "typed by hand");
      const before = build;
      for (let roll = 0; roll < 3; roll += 1) {
        const { build: next } = rollBuildDetailed(build, real, rng);
        variantsSeen.add(next.variant);
        expect(activeConflicts(next, real)).toEqual([]);
        expect(everyPickAvailable(next, real)).toBe(true);
        expect(next.edits).toEqual(before.edits);
        expect(next.roulette).toEqual(before.roulette);
        if (before.roulette.variantPinned) expect(next.variant).toBe(before.variant);
        for (const category of real.categoryById.values()) {
          const ids = next.selections[category.id] ?? [];
          const kept = before.edits[category.stepId] !== undefined || categoryState(before, category.id) === CATEGORY_PINNED;
          if (kept) {
            expect(ids).toEqual(before.selections[category.id] ?? []);
            continue;
          }
          if (categoryState(before, category.id) === CATEGORY_OFF) expect(ids).toEqual([]);
          for (const id of before.roulette.pinnedOptions[category.id] ?? []) expect(ids).toContain(id);
          expect(new Set(ids).size).toBe(ids.length);
          const pinnedCount = (before.roulette.pinnedOptions[category.id] ?? []).length;
          expect(ids.length).toBeLessThanOrEqual(Math.max(rollMaxOf(category), pinnedCount));
        }
        // Text of every kept step stays as it was.
        for (const step of real.steps) {
          if (isStepPinned(before, real, step.id)) expect(stepText(next, real, step.id)).toBe(stepText(before, real, step.id));
        }
        build = next;
      }
    }
    // The variant itself was rolled (it was not pinned everywhere).
    expect(variantsSeen.size).toBe(SUBJECT_VARIANTS.length);
  });

  it("AC2: never places a pick the kept picks exclude, and reports a Roll category it had to leave empty", () => {
    let build = pick(emptyBuild("man"), small, ["hair", "bald"]);
    build = setCategoryState(build, small, "hair", CATEGORY_PINNED);
    build = setVariantPinned(build, true);
    for (let seed = 1; seed <= 40; seed += 1) {
      const { build: next, unfilled } = rollBuildDetailed(build, small, createRng(seed));
      expect(next.selections.colour).toBeUndefined();
      expect(unfilled).toEqual([{ stepId: "subject", categoryId: "colour", categoryTitle: "Hair colour" }]);
      expect(activeConflicts(next, small)).toEqual([]);
    }
    // A pinned snowfall rules the beach out, so Setting always rolls the forest.
    let snowy = setCategoryState(pick(emptyBuild(), small, ["weather", "snow"]), small, "weather", CATEGORY_PINNED);
    snowy = setVariantPinned(snowy, true);
    for (let seed = 1; seed <= 40; seed += 1) expect(rollBuild(snowy, small, createRng(seed)).selections.setting).toEqual(["forest"]);
  });

  it("AC2: a category the variant does not offer is left empty and not reported", () => {
    const build = setVariantPinned(emptyBuild("woman"), true);
    for (let seed = 1; seed <= 20; seed += 1) {
      const { build: next, unfilled } = rollBuildDetailed(build, small, createRng(seed));
      expect(next.selections.beard).toBeUndefined();
      expect(unfilled.map((item) => item.categoryId)).not.toContain("beard");
    }
  });

  it("rolls the variant when unpinned, but only to variants that keep every pinned pick and its wording", () => {
    const variantsOver = (build) => new Set(Array.from({ length: 60 }, (_, seed) => rollBuild(build, small, createRng(seed)).variant));
    // Nothing pinned: every variant comes up.
    expect(variantsOver(emptyBuild("person"))).toEqual(new Set(SUBJECT_VARIANTS));
    // A pinned option the same in every variant does not hold the variant back.
    const curly = toggleOptionPin(emptyBuild("person"), small, "hair", "curly");
    expect(variantsOver(curly)).toEqual(new Set(SUBJECT_VARIANTS));
    // A pinned beard exists only for Man and Person.
    const beard = toggleOptionPin(emptyBuild("person"), small, "beard", "full-beard");
    expect(rollableVariants(beard, small)).toEqual(["man", "person"]);
    expect(variantsOver(beard)).toEqual(new Set(["man", "person"]));
    // A pinned age reads differently in every variant, so the variant stays.
    const age = setCategoryState(pick(emptyBuild("woman"), small, ["age", "young"]), small, "age", CATEGORY_PINNED);
    expect(variantsOver(age)).toEqual(new Set(["woman"]));
    // A hand-edited step keeps its own text, so only availability matters there.
    const edited = editStep(pick(emptyBuild("person"), small, ["age", "young"], ["beard", "full-beard"]), "subject", "my subject");
    expect(rollableVariants(edited, small)).toEqual(["man", "person"]);
    // The variant pin keeps the variant whatever is pinned.
    expect(variantsOver(setVariantPinned(emptyBuild("man"), true))).toEqual(new Set(["man"]));
  });

  it("rolls a multi-select count between zero and its roll maximum, keeping a pinned option without repeating it", () => {
    const counts = (catalog, build) => new Set(Array.from({ length: 120 }, (_, seed) => (rollBuild(build, catalog, createRng(seed)).selections.extras ?? []).length));
    const pinned = setVariantPinned(emptyBuild(), true);
    expect(counts(small, pinned)).toEqual(new Set([0, 1, 2]));
    // A declared rollMax (SW-7480 passes it through the resolver onto the category).
    const declared = resolvePromptBuilderCatalog({ schemaVersion: 1, steps: [{ id: "clothing", title: "Clothing", categories: [
      { id: "extras", title: "Accessories", selection: "multiple", options: ["hat", "scarf", "watch", "ring", "belt"].map((id) => option(id, `a ${id}`)) },
    ] }] }, { styleGroups: [], appearanceEntries: [] });
    declared.categoryById.get("extras").rollMax = 4;
    expect(counts(declared, pinned)).toEqual(new Set([0, 1, 2, 3, 4]));
    // A pinned watch is always there, once, and counts toward the rolled number.
    const watch = toggleOptionPin(pinned, small, "extras", "watch");
    for (let seed = 0; seed < 60; seed += 1) {
      const ids = rollBuild(watch, small, createRng(seed)).selections.extras;
      expect(ids.filter((id) => id === "watch")).toEqual(["watch"]);
      expect(ids.length).toBeLessThanOrEqual(2);
    }
  });

  it("a single-select Roll category always gets one pick, and a pinned option in it is kept", () => {
    const build = setVariantPinned(toggleOptionPin(emptyBuild(), small, "setting", "forest"), true);
    for (let seed = 0; seed < 30; seed += 1) {
      const next = rollBuild(build, small, createRng(seed));
      expect(next.selections.setting).toEqual(["forest"]);
      expect(next.selections.age).toHaveLength(1);
      expect(isOptionPinned(next, "setting", "forest")).toBe(true);
    }
  });
});

describe("Roll history (SW-7476)", () => {
  it("AC3: Back and Forward restore earlier rolls' selections without changing pins, states or hand edits", () => {
    const rng = createRng(11);
    let build = pick(emptyBuild("person"), real, ["environment-setting", real.categoryById.get("environment-setting").options[0].id]);
    build = setStepPinned(build, real, "environment", true);
    build = setCategoryState(build, real, "camera-look", CATEGORY_OFF);
    build = editStep(build, "pose", "my own pose");
    const start = rollSnapshot(build);
    let history = emptyRollHistory();
    const rolls = [];
    for (let roll = 0; roll < 3; roll += 1) {
      const next = rollBuild(build, real, rng);
      history = recordRoll(history, build, next);
      build = next;
      rolls.push(rollSnapshot(next));
    }
    expect(historyPosition(history)).toEqual({ roll: 3, rolls: 3 });
    expect(canGoForward(history)).toBe(false);
    const settings = { roulette: build.roulette, edits: build.edits };

    // Back to roll 2, roll 1, then the picks before the first roll.
    for (const [expected, roll] of [[rolls[1], 2], [rolls[0], 1], [start, null]]) {
      history = moveInHistory(history, -1);
      build = restoreSnapshot(build, real, history.entries[history.index]);
      expect(rollSnapshot(build)).toEqual(expected);
      expect(historyPosition(history).roll).toBe(roll);
      expect({ roulette: build.roulette, edits: build.edits }).toEqual(settings);
      expect(stepText(build, real, "pose")).toBe("my own pose");
    }
    expect(canGoBack(history)).toBe(false);
    expect(moveInHistory(history, -1)).toBe(history);

    // Forward again to roll 2.
    history = moveInHistory(moveInHistory(history, 1), 1);
    build = restoreSnapshot(build, real, history.entries[history.index]);
    expect(rollSnapshot(build)).toEqual(rolls[1]);
    expect({ roulette: build.roulette, edits: build.edits }).toEqual(settings);

    // A new roll from roll 2 drops roll 3 and becomes roll 3.
    const next = rollBuild(build, real, rng);
    history = recordRoll(history, build, next);
    expect(historyPosition(history)).toEqual({ roll: 3, rolls: 3 });
    expect(history.entries).toHaveLength(4);
  });

  it("records hand picks made since the last roll, so Back returns to them", () => {
    let build = setVariantPinned(emptyBuild(), true);
    let history = emptyRollHistory();
    let next = rollBuild(build, small, createRng(1));
    history = recordRoll(history, build, next);
    build = pick(next, small, ["extras", next.selections.extras?.includes("ring") ? "belt" : "ring"]);
    const handPicked = rollSnapshot(build);
    next = rollBuild(build, small, createRng(2));
    history = recordRoll(history, build, next);
    expect(history.entries.map((entry) => entry.roll)).toEqual([null, 1, null, 2]);
    history = moveInHistory(history, -1);
    expect(rollSnapshot(restoreSnapshot(next, small, history.entries[history.index]))).toEqual(handPicked);
  });

  it("keeps picks pinned after a roll when restoring an earlier one", () => {
    let build = setVariantPinned(emptyBuild(), true);
    let history = emptyRollHistory();
    const first = rollBuild(build, small, createRng(3));
    history = recordRoll(history, build, first);
    let second = rollBuild(first, small, createRng(4));
    history = recordRoll(history, first, second);
    second = setStepPinned(second, small, "environment", true);
    second = toggleOptionPin(second, small, "age", second.selections.age[0]);
    history = moveInHistory(history, -1);
    const restored = restoreSnapshot(second, small, history.entries[history.index]);
    expect(restored.selections.setting).toEqual(second.selections.setting);
    expect(restored.selections.weather).toEqual(second.selections.weather);
    expect(restored.selections.age).toEqual(second.selections.age);
    expect(restored.selections.hair).toEqual(first.selections.hair);
    expect(restored.roulette).toEqual(second.roulette);
  });
});

describe("Roulette pins and states in the build (SW-7476)", () => {
  it("pinning a step pins every category; unpinning returns them to Roll and drops the step's hand edit", () => {
    let build = setStepPinned(emptyBuild(), small, "subject", true);
    expect(small.stepById.get("subject").categories.map((category) => categoryState(build, category.id))).toEqual(Array(4).fill(CATEGORY_PINNED));
    expect(isStepPinned(build, small, "subject")).toBe(true);
    build = setCategoryState(build, small, "hair", CATEGORY_ROLL);
    expect(isStepPinned(build, small, "subject")).toBe(false);
    build = editStep(build, "environment", "typed");
    expect(isStepPinned(build, small, "environment")).toBe(true);
    build = setStepPinned(build, small, "environment", false);
    expect(build.edits).toEqual({});
    expect(isStepPinned(build, small, "environment")).toBe(false);
  });

  it("an option pin picks the option, brings an Off category back to Roll, and goes when the pick goes", () => {
    let build = setCategoryState(emptyBuild(), small, "extras", CATEGORY_OFF);
    build = toggleOptionPin(build, small, "extras", "hat");
    expect(build.selections.extras).toEqual(["hat"]);
    expect(categoryState(build, "extras")).toBe(CATEGORY_ROLL);
    expect(isOptionPinned(build, "extras", "hat")).toBe(true);
    build = setCategoryState(build, small, "extras", CATEGORY_OFF);
    expect(isOptionPinned(build, "extras", "hat")).toBe(false);
    build = toggleOptionPin(build, small, "extras", "hat");
    build = toggleOption(build, small, "extras", "hat");
    expect(build.roulette.pinnedOptions).toEqual({});
    // An option the variant lacks cannot be pinned.
    expect(toggleOptionPin(emptyBuild("woman"), small, "beard", "full-beard")).toEqual(emptyBuild("woman"));
  });

  it("Clear all keeps category states and the variant pin but drops option pins; Clear step and a variant switch drop the pins of the picks they drop", () => {
    let build = toggleOptionPin(setVariantPinned(emptyBuild("man"), true), small, "beard", "full-beard");
    build = setCategoryState(build, small, "weather", CATEGORY_OFF);
    const cleared = reducePromptBuild(build, { type: "clearAll" }, small);
    expect(cleared.roulette).toEqual({ variantPinned: true, categoryStates: { weather: CATEGORY_OFF }, pinnedOptions: {} });
    expect(reducePromptBuild(build, { type: "clearStep", stepId: "subject" }, small).roulette.pinnedOptions).toEqual({});
    expect(reducePromptBuild(build, { type: "setVariant", variant: "woman" }, small).roulette.pinnedOptions).toEqual({});
    expect(reducePromptBuild(build, { type: "setVariant", variant: "person" }, small).roulette.pinnedOptions).toEqual({ beard: ["full-beard"] });
  });

  it("normalizeBuild keeps valid pins and states, drops unknown ones, and gives an older build the defaults", () => {
    const { build, dropped, unreadable } = normalizeBuild({
      version: 1,
      variant: "man",
      selections: { age: ["young"], extras: ["hat", "ring"], beard: ["full-beard"] },
      roulette: {
        variantPinned: true,
        categoryStates: { age: "pinned", weather: "off", hair: "roll", colour: "sideways", ghost: "pinned" },
        pinnedOptions: { extras: ["ring", "scarf", "ring"], weather: ["snow"], ghost: ["x"], beard: "full-beard" },
      },
    }, small);
    expect(unreadable).toBeNull();
    expect(dropped).toEqual([]);
    expect(build.roulette).toEqual({ variantPinned: true, categoryStates: { age: "pinned", weather: "off" }, pinnedOptions: { extras: ["ring"] } });
    expect(normalizeBuild({ selections: { age: ["young"] } }, small).build.roulette).toEqual(emptyBuild().roulette);
    expect(normalizeBuild({ roulette: "pins" }, small).build.roulette).toEqual(emptyBuild().roulette);
    expect(normalizeBuild({ roulette: { variantPinned: "yes" } }, small).build.roulette.variantPinned).toBe(false);
    // A pin on a pick the variant drops goes with the pick.
    const woman = normalizeBuild({ variant: "woman", selections: { beard: ["full-beard"] }, roulette: { pinnedOptions: { beard: ["full-beard"] } } }, small);
    expect(woman.build.roulette.pinnedOptions).toEqual({});
    expect(woman.dropped.map((item) => item.optionId)).toEqual(["full-beard"]);
    // Off wins over an option pin stored with it.
    const off = normalizeBuild({ selections: { extras: ["hat"] }, roulette: { categoryStates: { extras: "off" }, pinnedOptions: { extras: ["hat"] } } }, small);
    expect(off.build.roulette.pinnedOptions).toEqual({});
  });

  it("keeps every step text when the picks round-trip through normalizeBuild after a roll", () => {
    const rolled = rollBuild(setStepPinned(emptyBuild("man"), real, "style", true), real, createRng(5));
    const restored = normalizeBuild(JSON.parse(JSON.stringify(rolled)), real);
    expect(restored.dropped).toEqual([]);
    expect(restored.build).toEqual(rolled);
    expect(stepTexts(restored.build, real)).toEqual(stepTexts(rolled, real));
  });
});
