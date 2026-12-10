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

// Evaluate the generated module's two `export const` lines.
function exportsOf(code) {
  const values = {};
  for (const match of code.matchAll(/^export const (\w+) = (.*);$/gm)) values[match[1]] = JSON.parse(match[2]);
  return values;
}

afterEach(() => {
  for (const root of roots) rmSync(root, { recursive: true, force: true });
  roots = [];
});

describe("virtual:help-topics (SW-7491)", () => {
  it("exports every topic with its anchors and the context index, and watches the files", () => {
    const root = helpRoot({
      "README.md": "# Authoring guide, not a topic\n",
      "pages/alpha.md": TOPIC("alpha", " See [beta](help:beta#simple-ui)."),
      "concepts/nested/beta.md": TOPIC("beta"),
    });
    const { resolved, code, watched } = load(editorGuidesPlugin({ helpRoot: root }), "virtual:help-topics");
    expect(resolved).toBe("\0virtual:help-topics");
    const { topics, contexts } = exportsOf(code);
    expect(topics.map((topic) => [topic.id, topic.group, topic.path, topic.anchors])).toEqual([
      ["beta", "concepts", "concepts/nested/beta.md", ["simple-ui"]],
      ["alpha", "pages", "pages/alpha.md", ["simple-ui"]],
    ]);
    expect(topics[1].body).toContain("See [beta](help:beta#simple-ui).");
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

  it("bundles the repository's own docs/help topics", () => {
    const { topics, contexts } = exportsOf(load(editorGuidesPlugin(), "virtual:help-topics").code);
    expect(topics.find((topic) => topic.id === "help")?.group).toBe("pages");
    expect(contexts["advanced:Help"]).toEqual({ topic: "help", anchor: null });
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
    expect(watched.some((file) => file.endsWith("config/manifests/builtin.models.jsonc"))).toBe(true);
    expect(watched.some((file) => file.endsWith("public/prompt-guides/generic-image.md"))).toBe(true);
    expect(watched.every((file) => /\.(md|jsonc?)$/.test(file))).toBe(true);
  });
});
