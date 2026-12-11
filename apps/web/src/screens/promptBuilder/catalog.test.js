import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import appearance from "../../../../../config/manifests/builtin.appearance.json";
import manifest from "../../../../../config/manifests/builtin.prompt-builder.json";
import { STYLE_GROUPS, styleTextForId } from "../../data/styleCatalog.js";
import {
  availableOptions,
  catalogView,
  DEFAULT_SUBJECT_VARIANT,
  isOptionAvailable,
  optionVariants,
  PROMPT_BUILDER_CATALOG,
  promptBuilderTilePath,
  resolvePromptBuilderCatalog,
  SUBJECT_VARIANTS,
  VARIANT_STEP_IDS,
} from "./catalog.js";

const publicDir = resolve(dirname(fileURLToPath(import.meta.url)), "../../../public");

function fixture(categories) {
  return { schemaVersion: 1, steps: [{ id: "style", title: "Style", categories }] };
}

describe("Prompt Builder catalog (SW-7472)", () => {
  it("resolves the shipped manifest into six steps in the fixed order with no problems", () => {
    expect(PROMPT_BUILDER_CATALOG.problems).toEqual([]);
    expect(PROMPT_BUILDER_CATALOG.steps.map((step) => step.title)).toEqual([
      "Subject", "Pose", "Clothing", "Style", "Environment", "Camera and light",
    ]);
    for (const step of PROMPT_BUILDER_CATALOG.steps) {
      for (const category of step.categories) {
        expect(category.stepId).toBe(step.id);
        expect(category.options.length).toBeGreaterThan(0);
        expect(["single", "multiple"]).toContain(category.selection);
      }
    }
  });

  it("ships a few authored options per category for the new-content steps, plus shot size and camera angle", () => {
    for (const stepId of ["subject", "pose", "clothing", "environment"]) {
      const step = PROMPT_BUILDER_CATALOG.stepById.get(stepId);
      expect(step.categories.length).toBeGreaterThan(0);
      for (const category of step.categories) {
        expect(category.options.length).toBeGreaterThanOrEqual(3);
        expect(category.options.every((option) => option.source.catalog === "authored")).toBe(true);
      }
    }
    const camera = PROMPT_BUILDER_CATALOG.stepById.get("camera-light");
    expect(camera.categories.map((category) => category.title)).toEqual(
      expect.arrayContaining(["Shot size", "Camera angle"]),
    );
  });

  it("references every style group by its existing id and resolves each option to its styles.json text and thumbnail", () => {
    const styleStep = PROMPT_BUILDER_CATALOG.stepById.get("style");
    expect(styleStep.categories.map((category) => category.title)).toEqual(STYLE_GROUPS.map((group) => group.name));
    for (const [index, category] of styleStep.categories.entries()) {
      const group = STYLE_GROUPS[index];
      expect(category.options.map((option) => option.id)).toEqual([group.id, ...group.styles.map((style) => style.id)]);
      for (const option of category.options) {
        expect(option.source).toEqual({ catalog: "styles", id: option.id });
        expect(option.phrase).toBe(styleTextForId(option.id).trim());
        expect(existsSync(resolve(publicDir, option.image.slice(1)))).toBe(true);
      }
    }
  });

  it("references appearance entries by axis and existing id, never copying their text into the manifest", () => {
    const camera = PROMPT_BUILDER_CATALOG.stepById.get("camera-light");
    const referenced = camera.categories.flatMap((category) => category.options).filter((option) => option.source.catalog === "appearance");
    expect(referenced.map((option) => option.id).sort()).toEqual(appearance.entries.map((entry) => entry.id).sort());
    for (const option of referenced) {
      const entry = appearance.entries.find((item) => item.id === option.id);
      expect(option.phrase).toBe((entry.variants.z_image ?? Object.values(entry.variants)[0]).prompt.trim());
      expect(option.title).toBe(entry.name);
    }
    const raw = readFileSync(resolve(publicDir, "../../../config/manifests/builtin.prompt-builder.json"), "utf8");
    for (const entry of appearance.entries) {
      for (const variant of Object.values(entry.variants)) expect(raw).not.toContain(variant.prompt);
    }
    for (const group of STYLE_GROUPS) {
      for (const style of group.styles) expect(raw).not.toContain(style.prompt);
    }
  });

  it("uses the requested appearance profile's wording and negative", () => {
    const moss = resolvePromptBuilderCatalog(manifest, { appearanceProfile: "moss" });
    const option = moss.categoryById.get("camera-film").options.find((item) => item.id === "film-kodak-portra-400");
    const entry = appearance.entries.find((item) => item.id === "film-kodak-portra-400");
    expect(option.phrase).toBe(entry.variants.moss.prompt);
    expect(option.negative).toBe(entry.variants.moss.negative);
  });

  it("reports an unknown style group or appearance axis instead of dropping it silently", () => {
    const resolved = resolvePromptBuilderCatalog(fixture([
      { id: "style-missing", selection: "single", ref: { catalog: "styles", group: "no-such-group" } },
      { id: "camera-missing", selection: "single", ref: { catalog: "appearance", axis: "lens" } },
    ]));
    expect(resolved.problems).toEqual([
      'Category style-missing references unknown style group "no-such-group".',
      'Category camera-missing references appearance axis "lens", which has no entries.',
    ]);
    expect(resolved.categoryById.get("style-missing").options).toEqual([]);
  });

  it("passes a declared Roulette maximum through to the resolved category and every view (SW-7480)", () => {
    const declared = manifest.steps.flatMap((step) => step.categories).filter((category) => "rollMax" in category);
    expect(declared.length).toBeGreaterThan(0);
    for (const step of PROMPT_BUILDER_CATALOG.steps) {
      for (const category of step.categories) {
        const source = manifest.steps.flatMap((item) => item.categories).find((item) => item.id === category.id);
        if ("rollMax" in source) {
          expect(category.selection).toBe("multiple");
          expect(category.rollMax).toBe(source.rollMax);
          for (const variant of SUBJECT_VARIANTS) {
            expect(catalogView(PROMPT_BUILDER_CATALOG, variant).categoryById.get(category.id).rollMax).toBe(source.rollMax);
          }
        } else {
          // Absent, not null: Roulette applies its own default.
          expect("rollMax" in category).toBe(false);
        }
      }
    }
    const resolved = resolvePromptBuilderCatalog(fixture([
      { id: "extras", title: "Extras", selection: "multiple", rollMax: 3, options: [{ id: "hat", title: "Hat", phrase: "a hat", tag: "hat" }] },
      { id: "looks", selection: "multiple", rollMax: 2, ref: { catalog: "appearance", axis: "look" } },
    ]), { styleGroups: [] });
    expect(resolved.categoryById.get("extras").rollMax).toBe(3);
    expect(resolved.categoryById.get("looks").rollMax).toBe(2);
  });

  it("passes a declared step rollAs through to the resolved step and every view (SW-7480)", () => {
    for (const step of PROMPT_BUILDER_CATALOG.steps) {
      const source = manifest.steps.find((item) => item.id === step.id);
      if ("rollAs" in source) {
        expect(step.rollAs).toBe(source.rollAs);
        for (const variant of SUBJECT_VARIANTS) expect(catalogView(PROMPT_BUILDER_CATALOG, variant).stepById.get(step.id).rollAs).toBe(source.rollAs);
      } else {
        // Absent, not null: Roulette treats an absent rollAs as "each".
        expect("rollAs" in step).toBe(false);
      }
    }
    expect(PROMPT_BUILDER_CATALOG.stepById.get("style").rollAs).toBe("one");
  });

  it("passes a declared display group through to plain and variant options in every view (SW-7480)", () => {
    for (const variant of SUBJECT_VARIANTS) {
      const view = catalogView(PROMPT_BUILDER_CATALOG, variant);
      for (const option of view.categoryById.get("clothing-outfit").options) expect(option.group).toEqual(expect.any(String));
      for (const option of view.categoryById.get("environment-setting").options) expect(["Indoor", "Outdoor"]).toContain(option.group);
      for (const option of view.categoryById.get("subject-hair-colour").options) expect("group" in option).toBe(false);
    }
    expect(PROMPT_BUILDER_CATALOG.categoryById.get("clothing-outfit").options[0].group).toBe("Casual");
    const resolved = resolvePromptBuilderCatalog(fixture([
      { id: "places", title: "Places", selection: "single", options: [
        { id: "attic", title: "Attic", group: " Indoor ", phrase: "in an attic", tag: "attic" },
        { id: "dune", title: "Dune", phrase: "on a dune", tag: "dune" },
      ] },
    ]), { styleGroups: [], appearanceEntries: [] });
    expect(resolved.categoryById.get("places").options.map((option) => option.group)).toEqual(["Indoor", undefined]);
  });

  it("reports an option id used in two categories", () => {
    const option = { id: "dup", title: "Dup", phrase: "dup", tag: "dup" };
    const resolved = resolvePromptBuilderCatalog(fixture([
      { id: "first", title: "First", selection: "single", options: [option] },
      { id: "second", title: "Second", selection: "single", options: [option] },
    ]), { styleGroups: [], appearanceEntries: [] });
    expect(resolved.problems).toEqual(['Option id "dup" appears in both first and second.']);
  });
});

function variantFixture(steps, exclusions) {
  return resolvePromptBuilderCatalog({ schemaVersion: 1, steps, exclusions }, { styleGroups: [], appearanceEntries: [] });
}

const forms = (phrase) => ({
  man: { phrase: `${phrase} (man)`, tag: phrase },
  woman: { phrase: `${phrase} (woman)`, tag: phrase },
  person: { phrase: `${phrase} (person)`, tag: phrase },
});

describe("Prompt Builder subject variants and exclusions (SW-7475)", () => {
  it("makes every Subject, Pose and Clothing category variant-dependent, and no other", () => {
    for (const step of PROMPT_BUILDER_CATALOG.steps) {
      const variantCategories = step.categories.filter((category) => category.subjectVariants);
      if (VARIANT_STEP_IDS.includes(step.id)) {
        // SW-7482: no variant falls back to a shared wording or preview tile.
        expect(variantCategories).toEqual(step.categories);
      } else {
        expect(variantCategories).toEqual([]);
      }
    }
  });

  it("reports an authored Subject, Pose or Clothing category that does not depend on the variant (SW-7482)", () => {
    const resolved = variantFixture([
      { id: "pose", title: "Pose", categories: [
        { id: "gaze", title: "Gaze", selection: "single", options: [{ id: "up", title: "Up", phrase: "looking up", tag: "up" }] },
      ] },
    ]);
    expect(resolved.problems).toEqual(["Category gaze in step pose must depend on the subject variant."]);
  });

  it("offers each variant its own wording and leaves out the options a variant lacks", () => {
    const age = (variant) => catalogView(PROMPT_BUILDER_CATALOG, variant).categoryById.get("subject-age").options[0];
    expect(age("man").phrase).toBe("a man in his early twenties");
    expect(age("woman").phrase).toBe("a woman in her early twenties");
    expect(age("person").phrase).toBe("a person in their early twenties");
    expect(age("man").tag).toBe("young man");
    expect(availableOptions(PROMPT_BUILDER_CATALOG, "woman", "subject-facial-hair")).toEqual([]);
    expect(optionVariants(PROMPT_BUILDER_CATALOG, "subject-facial-hair", "subject-facial-hair-moustache")).toEqual(["man"]);
    expect(optionVariants(PROMPT_BUILDER_CATALOG, "clothing-outfit", "clothing-outfit-evening-gown")).toEqual(["woman"]);
    expect(optionVariants(PROMPT_BUILDER_CATALOG, "subject-hair-colour", "subject-hair-colour-red")).toEqual(SUBJECT_VARIANTS);
    expect(isOptionAvailable(PROMPT_BUILDER_CATALOG, "woman", "subject-facial-hair", "subject-facial-hair-stubble")).toBe(false);
    expect(isOptionAvailable(PROMPT_BUILDER_CATALOG, "person", "subject-facial-hair", "subject-facial-hair-stubble")).toBe(true);
    expect(isOptionAvailable(PROMPT_BUILDER_CATALOG, "man", "subject-facial-hair", "no-such-option")).toBe(false);
  });

  it("gives every variant the same steps and categories, and leaves variant-free steps identical", () => {
    const [man, woman, person] = SUBJECT_VARIANTS.map((variant) => catalogView(PROMPT_BUILDER_CATALOG, variant));
    const shape = (view) => view.steps.map((step) => [step.id, step.categories.map((category) => category.id)]);
    expect(shape(man)).toEqual(shape(person));
    expect(shape(woman)).toEqual(shape(person));
    for (const stepId of ["style", "environment", "camera-light"]) {
      expect(man.stepById.get(stepId).categories).toEqual(person.stepById.get(stepId).categories);
      expect(woman.stepById.get(stepId).categories).toEqual(person.stepById.get(stepId).categories);
    }
  });

  it("writes the Person variant in gender-neutral words and gives every variant form a phrase and tag", () => {
    const gendered = /\b(he|she|him|his|her|hers|man|men|woman|women|male|female)\b/i;
    for (const step of PROMPT_BUILDER_CATALOG.steps) {
      for (const category of step.categories.filter((item) => item.subjectVariants)) {
        for (const option of category.options) {
          expect(Object.keys(option.variants).length).toBeGreaterThan(0);
          for (const form of Object.values(option.variants)) {
            expect(form.phrase).not.toBe("");
            expect(form.tag).not.toBe("");
          }
          if (option.variants.person) {
            expect(option.variants.person.phrase).not.toMatch(gendered);
            expect(option.variants.person.tag).not.toMatch(gendered);
          }
        }
      }
    }
  });

  it("resolves the shipped exclusions, both option pairs and option-to-category pairs", () => {
    expect(PROMPT_BUILDER_CATALOG.exclusions).toContainEqual({ type: "category", option: "subject-hair-shaved", category: "subject-hair-colour" });
    expect(PROMPT_BUILDER_CATALOG.exclusions).toContainEqual({ type: "options", options: ["clothing-footwear-barefoot", "environment-weather-snow"] });
    expect(PROMPT_BUILDER_CATALOG.exclusions.length).toBe(manifest.exclusions.length);
  });

  it("falls back to the default Person variant for an unknown one", () => {
    expect(DEFAULT_SUBJECT_VARIANT).toBe("person");
    expect(catalogView(PROMPT_BUILDER_CATALOG, "robot")).toBe(catalogView(PROMPT_BUILDER_CATALOG, "person"));
  });

  it("reports a variant category outside Subject, Pose and Clothing, and a variant option with no variants", () => {
    const resolved = variantFixture([
      { id: "subject", title: "Subject", categories: [
        { id: "age", title: "Age", selection: "single", subjectVariants: true, options: [
          { id: "young", title: "Young", variants: forms("young") },
          { id: "empty", title: "Empty", variants: {} },
        ] },
      ] },
      { id: "environment", title: "Environment", categories: [
        { id: "setting", title: "Setting", selection: "single", subjectVariants: true, options: [{ id: "beach", title: "Beach", variants: forms("beach") }] },
      ] },
    ]);
    expect(resolved.problems).toEqual([
      "Option empty in age exists in no subject variant.",
      "Category setting depends on the subject variant, which step environment does not allow.",
    ]);
  });

  it("reports unknown exclusion ids, a pair declared twice in either order, and an option excluding its own category", () => {
    const resolved = variantFixture(
      [
        { id: "subject", title: "Subject", categories: [
          { id: "hair", title: "Hair", selection: "single", subjectVariants: true, options: [{ id: "bald", title: "Bald", variants: forms("bald") }, { id: "curly", title: "Curly", variants: forms("curly") }] },
          { id: "colour", title: "Colour", selection: "single", subjectVariants: true, options: [{ id: "red", title: "Red", variants: forms("red") }] },
        ] },
      ],
      [
        { option: "bald", category: "colour" },
        { options: ["curly", "red"] },
        { options: ["red", "curly"] },
        { option: "bald", category: "hair" },
        { option: "ghost", category: "nowhere" },
        { options: ["bald", "ghost"] },
      ],
    );
    expect(resolved.problems).toEqual([
      "Exclusion options curly / red is declared more than once.",
      "Exclusion bald / hair excludes the option's own category.",
      'Exclusion ghost / nowhere names unknown option "ghost" and category "nowhere".',
      'Exclusion [bald, ghost] names unknown option "ghost".',
    ]);
    expect(resolved.exclusions).toEqual([
      { type: "category", option: "bald", category: "colour" },
      { type: "options", options: ["curly", "red"] },
    ]);
  });
});

describe("Prompt Builder preview tiles (SW-7482)", () => {
  const tileDir = resolve(publicDir, "prompt-builder");
  // The tiles ship in the app (E24): static files under public/, outside the JS bundle, which
  // together must stay at or under 50 MB.
  const MAX_TILE_BYTES = 50 * 1024 * 1024;

  const filesUnder = (dir) =>
    readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
      entry.isDirectory() ? filesUnder(resolve(dir, entry.name)) : [resolve(dir, entry.name)],
    );
  // A WebP file: "RIFF", the payload size, then "WEBP" (RIFF container, little-endian size).
  const isWebp = (bytes) =>
    bytes.length > 12 && bytes.toString("latin1", 0, 4) === "RIFF" && bytes.toString("latin1", 8, 12) === "WEBP" && bytes.readUInt32LE(4) + 8 === bytes.length;

  it("gives every option of every subject variant a non-empty WebP tile, and bundles no other tile", () => {
    const missing = [];
    const expected = new Set();
    let checked = 0;
    for (const variant of SUBJECT_VARIANTS) {
      for (const step of catalogView(PROMPT_BUILDER_CATALOG, variant).steps) {
        for (const category of step.categories) {
          for (const option of category.options) {
            checked += 1;
            const file = option.image ? resolve(publicDir, option.image.slice(1)) : null;
            if (!file || !existsSync(file) || (option.image.startsWith("/prompt-builder/") && !isWebp(readFileSync(file)))) {
              missing.push(`${variant} ${category.id}/${option.id}: ${option.image}`);
            }
            if (file) expected.add(file);
          }
        }
      }
    }
    expect(checked).toBeGreaterThan(0);
    expect(missing).toEqual([]);
    // Every file under public/prompt-builder is some option's tile: none is left orphaned.
    expect(filesUnder(tileDir).filter((file) => !expected.has(file))).toEqual([]);
  });

  it("derives each authored and appearance option's tile from its step, id and variant", () => {
    const view = catalogView(PROMPT_BUILDER_CATALOG, "woman");
    const build = view.categoryById.get("subject-build").options[0];
    expect(build.image).toBe(`/prompt-builder/subject/woman/${build.id}.webp`);
    const setting = view.categoryById.get("environment-setting").options[0];
    expect(setting.image).toBe(`/prompt-builder/environment/${setting.id}.webp`);
    const film = view.categoryById.get("camera-film").options[0];
    expect(film.image).toBe(`/prompt-builder/appearance/${film.id}.webp`);
    expect(promptBuilderTilePath({ stepId: "pose", optionId: "x", variant: "man" })).toBe("/prompt-builder/pose/man/x.webp");
    // A manifest that names an image keeps it.
    const resolved = resolvePromptBuilderCatalog(fixture([
      { id: "style-own", title: "Own", selection: "single", options: [{ id: "own", title: "Own", phrase: "own", image: "/prompt-builder/custom/own.webp" }] },
    ]));
    expect(resolved.categoryById.get("style-own").options[0].image).toBe("/prompt-builder/custom/own.webp");
  });

  it("keeps the bundled tiles at or under 50 MB", () => {
    const sizeOf = (dir) =>
      readdirSync(dir, { withFileTypes: true }).reduce(
        (total, entry) => total + (entry.isDirectory() ? sizeOf(resolve(dir, entry.name)) : statSync(resolve(dir, entry.name)).size),
        0,
      );
    const bytes = sizeOf(tileDir);
    expect(bytes).toBeGreaterThan(0);
    expect(bytes).toBeLessThanOrEqual(MAX_TILE_BYTES);
  });
});
