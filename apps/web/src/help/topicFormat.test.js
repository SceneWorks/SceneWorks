// SW-7491 — help topic front matter and corpus validation. The build (virtual:help-topics) and
// the integrity test both run buildHelpCorpus, so each rule here is a build failure too.

import { describe, expect, it } from "vitest";
import { buildHelpCorpus, parseFrontMatter, parseHelpTopic } from "./topicFormat.js";

function topic({ id = "alpha", extra = "", body = "Intro.\n\n## Simple UI\n\nText.\n", applies = "[advanced:Alpha, simple:alpha#simple-ui]", related = "[]" } = {}) {
  return `---
id: ${id}
title: ${id[0].toUpperCase()}${id.slice(1)}
kind: page
summary: One sentence about ${id}.
keywords: [${id}, word]
related: ${related}
appliesTo: ${applies}
${extra}---

${body}`;
}

const file = (path, text) => ({ path, text });

describe("help front matter (SW-7491)", () => {
  it("reads plain values, quoted values, inline lists and block lists", () => {
    const errors = [];
    const { data, body } = parseFrontMatter(`---
id: alpha
title: "Alpha: the first"
keywords: [one, "two, three", four]
appliesTo:
  - advanced:Alpha
  - simple:alpha#simple-ui
related: []
order: 7
---
Body`, "x.md", errors);
    expect(errors).toEqual([]);
    expect(data).toEqual({
      id: "alpha",
      title: "Alpha: the first",
      keywords: ["one", "two, three", "four"],
      appliesTo: ["advanced:Alpha", "simple:alpha#simple-ui"],
      related: [],
      order: "7",
    });
    expect(body).toBe("Body");
  });

  it("reports missing, unknown, repeated and unquoted fields with the file and line", () => {
    const errors = [];
    parseFrontMatter("---\nid: a\nid: b\napplies_to: [x]\nsummary: Note: this breaks YAML\n---\n", "docs/help/pages/a.md", errors);
    expect(errors).toEqual([
      'docs/help/pages/a.md:3: "id" is set twice',
      'docs/help/pages/a.md:4: unknown front-matter field "applies_to"',
      'docs/help/pages/a.md:5: put this value in double quotes (it contains ": ", " #" or starts with a YAML symbol)',
    ]);
    const missing = parseHelpTopic("---\nid: a\ntitle: A\n---\nBody", "pages/a.md").errors;
    for (const field of ["kind", "summary", "keywords", "related", "appliesTo"]) {
      expect(missing).toContain(`docs/help/pages/a.md: missing required front-matter field "${field}"`);
    }
    expect(parseHelpTopic("No front matter", "pages/a.md").errors).toEqual(['docs/help/pages/a.md: must start with a "---" front-matter block']);
  });

  it("checks id, kind, keywords, folder, appliesTo grammar and headings", () => {
    const { errors } = parseHelpTopic(
      topic({ id: "Bad_Id", applies: "[Image]", body: "# Title again\n\n## Same\n\n## Same\n" }).replace("kind: page", "kind: tutorial").replace("[Bad_Id, word]", "[]"),
      "misc/bad.md",
    );
    expect(errors).toEqual(expect.arrayContaining([
      'docs/help/misc/bad.md: id "Bad_Id" must be kebab-case (a-z, 0-9, single hyphens)',
      "docs/help/misc/bad.md: kind \"tutorial\" must be one of concept, page, sub-view, task, reference",
      "docs/help/misc/bad.md: keywords needs at least one entry",
      "docs/help/misc/bad.md: put topics under one of docs/help/getting-started/, docs/help/concepts/, docs/help/pages/, docs/help/reference/",
      'docs/help/misc/bad.md: appliesTo "Image" must be <advanced|simple>:<page>[/<subView>][#<anchor>]',
      'docs/help/misc/bad.md:11: start sections at "##" — the title comes from front matter',
      'docs/help/misc/bad.md:15: heading anchor "same" is used twice in this topic',
    ]));
  });

  it("records headings, anchors and group, ignoring headings inside code fences", () => {
    const { topic: parsed, errors } = parseHelpTopic(topic({ body: "## Model & output\n\n```\n## not a heading\n```\n\n### Quant tier\n\n## Simple UI\n" }), "pages/alpha.md");
    expect(errors).toEqual([]);
    expect(parsed.anchors).toEqual(["model--output", "quant-tier", "simple-ui"]);
    expect(parsed.group).toBe("pages");
    expect(parsed.order).toBe(1000);
  });
});

describe("help corpus (SW-7491)", () => {
  it("indexes contexts and accepts valid links", () => {
    const { topics, contexts, errors } = buildHelpCorpus([
      file("pages/alpha.md", topic({ related: "[beta]", body: "See [beta](help:beta#usage) and [below](#simple-ui).\n\n## Simple UI\n" })),
      file("concepts/beta.md", topic({ id: "beta", applies: "[advanced:Alpha/tab=beta#usage]", body: "## Usage\n\nBack to [alpha](help:alpha).\n" })),
    ]);
    expect(errors).toEqual([]);
    expect(topics.map((entry) => entry.id)).toEqual(["beta", "alpha"]);
    expect(contexts).toEqual({
      "advanced:Alpha": { topic: "alpha", anchor: null },
      "simple:alpha": { topic: "alpha", anchor: "simple-ui" },
      "advanced:Alpha/tab=beta": { topic: "beta", anchor: "usage" },
    });
  });

  it("fails duplicate ids, duplicate context claims, missing related topics and broken links", () => {
    const { errors } = buildHelpCorpus([
      file("pages/alpha.md", topic({ related: "[ghost]", body: "[x](help:ghost) [y](help:alpha#nowhere) [z](#nope) [w](help:Bad)\n\n## Simple UI\n" })),
      file("pages/alpha-copy.md", topic({ applies: "[advanced:Alpha, simple:other#missing-section]" })),
    ]);
    expect(errors).toEqual(expect.arrayContaining([
      'docs/help/pages/alpha.md: topic id "alpha" is already used by docs/help/pages/alpha-copy.md',
      'docs/help/pages/alpha.md: context "advanced:Alpha" is already claimed by docs/help/pages/alpha-copy.md',
      'docs/help/pages/alpha-copy.md: appliesTo "simple:other#missing-section" names an anchor this topic does not have',
      'docs/help/pages/alpha.md: related topic "ghost" does not exist',
      'docs/help/pages/alpha.md:11: help link "help:ghost" points at missing topic "ghost"',
      'docs/help/pages/alpha.md:11: help link "help:alpha#nowhere" points at missing anchor "nowhere" in "alpha"',
      'docs/help/pages/alpha.md:11: help link "#nope" points at missing anchor "nope" in "alpha"',
      'docs/help/pages/alpha.md:11: malformed help link "help:Bad" (use help:<topic>#<anchor>)',
    ]));
  });
});
