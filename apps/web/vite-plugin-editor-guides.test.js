// The first-party guides plugin: `virtual:help-topics` (SW-7491) bundles docs/help/<group>/*.md
// as parsed, validated topics and fails the build on a broken topic; the older guide modules
// keep exporting their documents unchanged.

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import editorGuidesPlugin from "./vite-plugin-editor-guides.js";

const TOPIC = (id, extra = "") => `---
id: ${id}
title: Topic ${id}
kind: page
summary: About ${id}.
keywords: [${id}]
related: []
appliesTo: [advanced:${id === "alpha" ? "Alpha" : "Beta"}, simple:${id}#simple-ui]
---

Intro.${extra}

## Simple UI

Simple text.
`;

let roots = [];
function helpRoot(files) {
  const root = mkdtempSync(join(tmpdir(), "help-topics-"));
  roots.push(root);
  for (const [path, text] of Object.entries(files)) {
    mkdirSync(join(root, path, ".."), { recursive: true });
    writeFileSync(join(root, path), text);
  }
  return root;
}

function load(plugin, id) {
  const watched = [];
  const resolved = plugin.resolveId(id);
  const code = plugin.load.call({ addWatchFile: (file) => watched.push(file) }, resolved);
  return { resolved, code, watched };
}

// Evaluate a generated module; its `() => import("virtual:...")` loaders load that module from
// the same plugin.
function evaluate(plugin, id) {
  const { code } = load(plugin, id);
  const exports = {};
  new Function("exports", "load", code.replace(/export const (\w+) =/g, "exports.$1 =").replace(/\(\) => import\(/g, "() => load("))(
    exports,
    async (child) => evaluate(plugin, child),
  );
  return exports;
}

afterEach(() => {
  for (const root of roots) rmSync(root, { recursive: true, force: true });
  roots = [];
});

describe("virtual:help-topics (SW-7491)", () => {
  it("exports every topic with its anchors and the context index, and watches the files", async () => {
    const root = helpRoot({
      "README.md": "# Authoring guide, not a topic\n",
      "pages/alpha.md": TOPIC("alpha", " See [beta](help:beta#simple-ui)."),
      "concepts/nested/beta.md": TOPIC("beta"),
    });
    const plugin = editorGuidesPlugin({ helpRoot: root });
    const { resolved, watched } = load(plugin, "virtual:help-topics");
    expect(resolved).toBe("\0virtual:help-topics");
    const { topics, contexts, bodies, searchShards } = evaluate(plugin, "virtual:help-topics");
    expect(topics.map((topic) => [topic.id, topic.group, topic.path, topic.anchors])).toEqual([
      ["beta", "concepts", "concepts/nested/beta.md", ["simple-ui"]],
      ["alpha", "pages", "pages/alpha.md", ["simple-ui"]],
    ]);
    // SW-F404: bodies and the search corpus are separate lazy modules, not in the topic index.
    expect(topics.every((topic) => !("body" in topic))).toBe(true);
    expect(Object.keys(bodies)).toEqual(["beta", "alpha"]);
    expect(plugin.resolveId("virtual:help-body-alpha")).toBe("\0virtual:help-body-alpha");
    expect((await bodies.alpha()).body).toContain("See [beta](help:beta#simple-ui).");
    expect(searchShards).toHaveLength(1);
    expect((await searchShards[0]()).sections).toEqual([
      ["beta", [[null, null, "Intro."], ["simple-ui", "Simple UI", "Simple text."]]],
      ["alpha", [[null, null, "Intro. See beta."], ["simple-ui", "Simple UI", "Simple text."]]],
    ]);
    expect(() => load(plugin, "virtual:help-body-gamma")).toThrow(/no help topic has this id/);
    expect(contexts).toEqual({
      "advanced:Beta": { topic: "beta", anchor: null },
      "simple:beta": { topic: "beta", anchor: "simple-ui" },
      "advanced:Alpha": { topic: "alpha", anchor: null },
      "simple:alpha": { topic: "alpha", anchor: "simple-ui" },
    });
    expect(watched.sort()).toEqual([join(root, "concepts/nested/beta.md"), join(root, "pages/alpha.md")]);
    expect(watched).not.toContain(join(root, "README.md"));
  });

  it("fails the build with every topic error, file and line", () => {
    const root = helpRoot({
      "pages/alpha.md": TOPIC("alpha", " Broken [link](help:gamma)."),
      "pages/beta.md": TOPIC("beta").replace("summary: About beta.\n", ""),
    });
    expect(() => load(editorGuidesPlugin({ helpRoot: root }), "virtual:help-topics")).toThrow(
      /Help topics have 2 error\(s\)[\s\S]*docs\/help\/pages\/beta\.md: missing required front-matter field "summary"[\s\S]*docs\/help\/pages\/alpha\.md:11: help link "help:gamma" points at missing topic "gamma"/,
    );
  });

  it("bundles the repository's own docs/help topics", async () => {
    const plugin = editorGuidesPlugin();
    const { topics, contexts, bodies, searchShards } = evaluate(plugin, "virtual:help-topics");
    expect(topics.find((topic) => topic.id === "help")?.group).toBe("pages");
    expect(contexts["advanced:Help"]).toEqual({ topic: "help", anchor: null });
    expect(Object.keys(bodies)).toEqual(topics.map((topic) => topic.id));
    // The search corpus covers every topic once, in topic order, across shards that each stay
    // near the shard size however much help there is.
    const shards = await Promise.all(searchShards.map((loadShard) => loadShard()));
    expect(shards.flatMap(({ sections }) => sections.map(([id]) => id))).toEqual(topics.map((topic) => topic.id));
    for (const { sections } of shards) {
      const largest = Math.max(...sections.map((entry) => JSON.stringify(entry).length));
      expect(JSON.stringify(sections).length).toBeLessThanOrEqual(160_000 + largest);
    }
  });

  it("still exports the editor and RefMod guides and ignores other modules", () => {
    const plugin = editorGuidesPlugin();
    expect(load(plugin, "virtual:editor-guides").code).toMatch(/^export const scriptGuide = "[\s\S]*export const operatorGuide = /);
    expect(load(plugin, "virtual:refmod-guide").code).toMatch(/^export const refModGuide = "/);
    expect(plugin.resolveId("virtual:other")).toBeNull();
    expect(plugin.load("\0virtual:other")).toBeNull();
  });
});

describe("virtual:prompt-guides (SW-7494)", () => {
  it("lists the guide files and watches the guide files and manifests, never a directory", () => {
    const { resolved, code, watched } = load(editorGuidesPlugin(), "virtual:prompt-guides");
    expect(resolved).toBe("\0virtual:prompt-guides");
    expect(code).toContain("/prompt-guides/generic-image.md");
    expect(watched.some((file) => file.endsWith(join("config", "manifests", "builtin.models.jsonc")))).toBe(true);
    expect(watched.some((file) => file.endsWith(join("public", "prompt-guides", "generic-image.md")))).toBe(true);
    expect(watched.every((file) => /\.(md|jsonc?)$/.test(file))).toBe(true);
  });
});
