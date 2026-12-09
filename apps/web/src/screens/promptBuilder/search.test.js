import { describe, expect, it } from "vitest";
import { catalogView, PROMPT_BUILDER_CATALOG } from "./catalog.js";
import { searchCatalog, searchTerms } from "./search.js";

const ids = ({ groups }) => groups.flatMap((group) => group.categories.flatMap((item) => item.options.map((option) => option.id)));
const search = (variant, query, limit) => searchCatalog(PROMPT_BUILDER_CATALOG, variant, query, limit);

describe("Prompt Builder search (SW-7475)", () => {
  it("matches nothing for an empty or blank query", () => {
    expect(searchTerms("  ")).toEqual([]);
    expect(search("person", "")).toEqual({ groups: [], total: 0 });
    expect(search("person", "   ")).toEqual({ groups: [], total: 0 });
  });

  it("matches titles and phrases case-insensitively, across steps, grouped by step in step order", () => {
    // "Beach" is a title; "mossy" appears only in the forest clearing's phrase.
    expect(ids(search("person", "BEACH"))).toContain("environment-setting-beach");
    expect(ids(search("person", "mossy"))).toContain("environment-setting-forest");
    expect(ids(search("person", "mossy"))).not.toContain("environment-setting-beach");
    const results = search("person", "close");
    const stepIds = results.groups.map((group) => group.step.id);
    expect(stepIds).toEqual(expect.arrayContaining(["pose", "camera-light"]));
    expect(stepIds).toEqual(PROMPT_BUILDER_CATALOG.steps.map((step) => step.id).filter((id) => stepIds.includes(id)));
    expect(ids(results)).toEqual(expect.arrayContaining(["pose-gaze-closed", "camera-shot-close-up"]));
    expect(results.total).toBe(ids(results).length);
  });

  it("searches referenced Style and Camera and light entries too", () => {
    const results = search("person", "portra");
    expect(results.groups.map((group) => group.step.id)).toContain("camera-light");
    expect(ids(results)).toContain("film-kodak-portra-400");
    const someStyle = PROMPT_BUILDER_CATALOG.stepById.get("style").categories[0].options[1];
    expect(ids(search("person", someStyle.title))).toContain(someStyle.id);
  });

  it("requires every term and searches the variant's own wording", () => {
    expect(ids(search("person", "sandy waves"))).toEqual(["environment-setting-beach"]);
    expect(ids(search("person", "sandy snow"))).toEqual([]);
    expect(ids(search("man", "his chair"))).toEqual(["pose-body-seated"]);
    expect(ids(search("person", "his chair"))).toEqual([]);
    // An option the variant lacks is never a result.
    expect(ids(search("woman", "moustache"))).toEqual([]);
    expect(ids(search("man", "moustache"))).toEqual(["subject-facial-hair-moustache"]);
  });

  it("finds options by their display group: outfit types and Indoor or Outdoor settings (SW-7480)", () => {
    const view = catalogView(PROMPT_BUILDER_CATALOG, "person");
    const inGroup = (group) => view.searchIndex.filter((entry) => entry.option.group === group).map((entry) => entry.option.id);
    for (const group of ["Formal", "Sleepwear", "Swimwear", "Indoor", "Outdoor"]) {
      const members = inGroup(group);
      expect(members.length).toBeGreaterThan(0);
      expect(ids(search("person", group.toLowerCase()))).toEqual(expect.arrayContaining(members));
    }
    expect(ids(search("person", "indoor"))).toContain("environment-setting-kitchen");
    expect(ids(search("person", "indoor"))).not.toContain("environment-setting-beach");
    expect(ids(search("person", "outdoor"))).toContain("environment-setting-beach");
    expect(ids(search("person", "swimwear"))).toContain("clothing-outfit-wetsuit");
  });

  it("caps the shown matches at the limit, in catalog order, while counting them all", () => {
    const all = search("person", "a");
    expect(all.total).toBeGreaterThan(100);
    const capped = search("person", "a", 25);
    expect(capped.total).toBe(all.total);
    expect(ids(capped)).toEqual(ids(all).slice(0, 25));
  });

  it("uses each view's precomputed lowercase index of title and phrase", () => {
    const view = catalogView(PROMPT_BUILDER_CATALOG, "man");
    const entry = view.searchIndex.find((item) => item.option.id === "pose-body-seated");
    expect(entry).toMatchObject({ stepId: "pose", categoryId: "pose-body" });
    expect(entry.text).toBe(`${entry.option.title} ${entry.option.phrase}`.toLowerCase());
    const grouped = view.searchIndex.find((item) => item.option.id === "clothing-outfit-pajamas");
    expect(grouped.text).toBe(`${grouped.option.title} ${grouped.option.phrase} ${grouped.option.group}`.toLowerCase());
    expect(view.searchIndex.length).toBe(view.steps.flatMap((step) => step.categories.flatMap((category) => category.options)).length);
  });
});
