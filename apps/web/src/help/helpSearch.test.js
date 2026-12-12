// SW-7492 (E8) — help search: sections, ranking, prefixes, typos and snippets.

import { describe, expect, it } from "vitest";
import { plainText, searchHelp, snippet, topicSections } from "./helpSearch.js";

const topic = (id, title, body, { summary = `About ${title}.`, keywords = [id] } = {}) => ({ id, title, summary, keywords, body });

const TOPICS = [
  topic("models", "Models", "Download and manage models.\n\n## Quant tier\n\nThe **Quant tier** picks the precision a model runs at.\n\n## Linked libraries\n\nPoint at a folder of models.\n"),
  topic("queue", "Queue", "Every job in one list.\n\n## Filters and bulk actions\n\n**Clear completed** removes finished jobs from the list.\n\n```\n## not a heading\n```\n"),
  topic("glossary", "Glossary", "Terms used across the app.\n\n## Tier\n\nA quant tier trades memory for quality; see Models.\n", { keywords: ["terms", "words"] }),
];

describe("help search (SW-7492)", () => {
  it("splits a topic into its introduction and one section per heading", () => {
    const sections = topicSections(TOPICS[1]);
    expect(sections.map((section) => [section.anchor, section.heading])).toEqual([
      [null, null],
      ["filters-and-bulk-actions", "Filters and bulk actions"],
    ]);
    // The introduction carries the title, summary and keywords; sections carry the title weakly.
    expect(sections[0]).toMatchObject({ title: "Queue", topicTitle: "", summary: "About Queue.", keywords: "queue" });
    expect(sections[1]).toMatchObject({ title: "", topicTitle: "Queue", summary: "", keywords: "" });
    // A heading inside fenced code is text, not a section.
    expect(sections[1].text).toContain("not a heading");
  });

  it("strips Markdown to the text a reader sees", () => {
    expect(plainText("## Title\n\n- **Bold** and `code` with [a link](help:x#y)\n\n| A | B |\n|---|---|\n| 1 | 2 |"))
      .toBe("Title Bold and code with a link A B 1 2");
  });

  it("ranks the section named after a control above passing mentions", () => {
    const results = searchHelp(TOPICS, "quant tier");
    expect(results[0]).toMatchObject({ topic: "models", anchor: "quant-tier", title: "Models", heading: "Quant tier" });
    expect(results.map((result) => result.id)).toContain("glossary#tier");
    expect(results[0].snippet).toEqual({ before: "The ", match: "Quant", after: " tier picks the precision a model runs at." });
  });

  it("matches the word still being typed as a prefix", () => {
    expect(searchHelp(TOPICS, "clear compl")[0]).toMatchObject({ topic: "queue", anchor: "filters-and-bulk-actions" });
    expect(searchHelp(TOPICS, "glos")[0]).toMatchObject({ topic: "glossary", anchor: null, heading: null });
  });

  it("tolerates a one-letter typo", () => {
    expect(searchHelp(TOPICS, "qusnt tier")[0]).toMatchObject({ topic: "models", anchor: "quant-tier" });
    expect(searchHelp(TOPICS, "libaries")[0]).toMatchObject({ topic: "models", anchor: "linked-libraries" });
    expect(searchHelp(TOPICS, "zzzz")).toEqual([]);
  });

  it("searches summaries and keywords on the introduction", () => {
    expect(searchHelp(TOPICS, "words")[0]).toMatchObject({ topic: "glossary", anchor: null });
    const viaSummary = searchHelp([topic("solo", "Solo", "## Only\n\nBody.", { summary: "Explains the lighthouse." })], "lighthouse");
    expect(viaSummary[0]).toMatchObject({ topic: "solo", anchor: null });
    expect(viaSummary[0].snippet.match).toBe("lighthouse");
  });

  it("returns nothing for an empty query", () => {
    expect(searchHelp(TOPICS, "   ")).toEqual([]);
  });

  it("shows the text around the longest matched word, trimmed at word boundaries", () => {
    const text = `${"lead ".repeat(30)}to the target word ${"tail ".repeat(40)}`.trim();
    const shown = snippet(text, ["to", "target"]);
    expect(shown.match).toBe("target");
    expect(shown.before.startsWith("…")).toBe(true);
    expect(shown.after.endsWith("…")).toBe(true);
    expect(shown.before.length).toBeLessThanOrEqual(52);
    expect(snippet("short text", ["absent"])).toEqual({ before: "short text", match: "", after: "" });
  });
});
