import { describe, expect, it } from "vitest";
import { PROMPT_BUILDER_CATALOG } from "./catalog.js";
import { searchCatalog, searchTerms } from "./search.js";

const ids = (results) => results.flatMap((group) => group.categories.flatMap((item) => item.options.map((option) => option.id)));

describe("Prompt Builder search (SW-7475)", () => {
  it("matches nothing for an empty or blank query", () => {
    expect(searchTerms("  ")).toEqual([]);
    expect(searchCatalog(PROMPT_BUILDER_CATALOG, "person", "")).toEqual([]);
    expect(searchCatalog(PROMPT_BUILDER_CATALOG, "person", "   ")).toEqual([]);
  });

  it("matches titles and phrases case-insensitively, across steps, grouped by step in step order", () => {
    // "Beach" is a title; "mossy" appears only in the forest clearing's phrase.
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "person", "BEACH"))).toContain("environment-setting-beach");
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "person", "mossy"))).toContain("environment-setting-forest");
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "person", "mossy"))).not.toContain("environment-setting-beach");
    const results = searchCatalog(PROMPT_BUILDER_CATALOG, "person", "close");
    const stepIds = results.map((group) => group.step.id);
    expect(stepIds).toEqual(expect.arrayContaining(["pose", "camera-light"]));
    expect(stepIds).toEqual(PROMPT_BUILDER_CATALOG.steps.map((step) => step.id).filter((id) => stepIds.includes(id)));
    expect(ids(results)).toEqual(expect.arrayContaining(["pose-gaze-closed", "camera-shot-close-up"]));
  });

  it("searches referenced Style and Camera and light entries too", () => {
    const results = searchCatalog(PROMPT_BUILDER_CATALOG, "person", "portra");
    expect(results.map((group) => group.step.id)).toContain("camera-light");
    expect(ids(results)).toContain("film-kodak-portra-400");
    const styleStep = PROMPT_BUILDER_CATALOG.stepById.get("style");
    const someStyle = styleStep.categories[0].options[1];
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "person", someStyle.title))).toContain(someStyle.id);
  });

  it("requires every term and searches the variant's own wording", () => {
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "person", "sandy waves"))).toEqual(["environment-setting-beach"]);
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "person", "sandy snow"))).toEqual([]);
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "man", "his elbows"))).toEqual(["pose-body-seated"]);
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "person", "his elbows"))).toEqual([]);
    // An option the variant lacks is never a result.
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "woman", "moustache"))).toEqual([]);
    expect(ids(searchCatalog(PROMPT_BUILDER_CATALOG, "man", "moustache"))).toEqual(["subject-facial-hair-moustache"]);
  });
});
