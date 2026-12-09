import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import appearance from "../../../../../config/manifests/builtin.appearance.json";
import manifest from "../../../../../config/manifests/builtin.prompt-builder.json";
import { STYLE_GROUPS, styleTextForId } from "../../data/styleCatalog.js";
import { PROMPT_BUILDER_CATALOG, resolvePromptBuilderCatalog } from "./catalog.js";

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
        expect(category.options.length).toBeLessThanOrEqual(6);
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

  it("reports an option id used in two categories", () => {
    const option = { id: "dup", title: "Dup", phrase: "dup", tag: "dup" };
    const resolved = resolvePromptBuilderCatalog(fixture([
      { id: "first", title: "First", selection: "single", options: [option] },
      { id: "second", title: "Second", selection: "single", options: [option] },
    ]), { styleGroups: [], appearanceEntries: [] });
    expect(resolved.problems).toEqual(['Option id "dup" appears in both first and second.']);
  });
});
