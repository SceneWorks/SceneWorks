// SW-7494 — the existing guides as help topics, and the generated Prompt Guides list.
//   AC1: docs/refmods.md, docs/film-editor.md and docs/film-script-writing.md are topics served
//        from those files; every section a RefModGuideLink names still resolves.
//   AC2: the Prompt Guides topic lists every guide in public/prompt-guides and opens one.

import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import editorGuidesPlugin from "../../vite-plugin-editor-guides.js";
import { guideSections } from "../components/RefModGuide.jsx";
import { click, mountRoot, settle, unmountRoot } from "../testUtils/dom.js";
import { buildPromptGuideIndex } from "./promptGuideIndex.js";
import { PromptGuideList } from "./PromptGuideList.jsx";

const HERE = dirname(fileURLToPath(import.meta.url));
const SRC = resolve(HERE, "..");
const REPO = resolve(HERE, "../../../..");
const GUIDE_FILES = { "refmods-guide": "refmods.md", "film-editor-guide": "film-editor.md", "film-script-writing-guide": "film-script-writing.md" };

// What `import "virtual:help-topics"` yields, from the plugin's own load hook.
function pluginModule(id) {
  const plugin = editorGuidesPlugin();
  const source = plugin.load.call({ addWatchFile() {} }, plugin.resolveId(id));
  const exports = {};
  new Function("exports", source.replace(/export const (\w+) =/g, "exports.$1 ="))(exports);
  return exports;
}

describe("existing guides as help topics (SW-7494)", () => {
  const { topics, contexts } = pluginModule("virtual:help-topics");
  // Each body is its own lazy module (SW-F404); `virtual:help-body-<id>` is what its loader imports.
  const byId = new Map(topics.map((topic) => [topic.id, { ...topic, body: pluginModule(`virtual:help-body-${topic.id}`).body }]));

  it.each(Object.entries(GUIDE_FILES))("serves %s from docs/%s with sidecar metadata", (id, file) => {
    const topic = byId.get(id);
    expect(topic, id).toBeTruthy();
    expect(topic.title).toBeTruthy();
    expect(topic.summary).toBeTruthy();
    expect(topic.keywords.length).toBeGreaterThan(0);
    expect(topic.related.length).toBeGreaterThan(0);
    for (const related of topic.related) expect(byId.has(related), related).toBe(true);
    // The body is the guide's own text: same headings, in order, minus the H1 the title replaces.
    const source = readFileSync(join(REPO, "docs", file), "utf8");
    const headings = [...source.matchAll(/^(#{2,6})\s+(.*)$/gm)].map((match) => match[2].trim());
    expect(topic.headings.map((heading) => heading.text)).toEqual(headings);
    expect(topic.body).not.toMatch(/^# /m);
  });

  it("keeps every anchor the RefMod guide dialog knows", () => {
    const anchors = byId.get("refmods-guide").anchors;
    const sections = guideSections(readFileSync(join(REPO, "docs/refmods.md"), "utf8"));
    for (const anchor of sections.flatMap((section) => section.anchors).filter((anchor) => anchor !== "overview")) {
      expect(anchors, anchor).toContain(anchor);
    }
  });

  it("links the guides to each other as help topics and to other docs on GitHub", () => {
    expect(byId.get("film-editor-guide").body).toContain("](help:film-script-writing-guide)");
    expect(byId.get("film-script-writing-guide").body).toContain("](help:film-editor-guide)");
    expect(byId.get("film-editor-guide").body).toContain(
      "](https://github.com/SceneWorks/SceneWorks/blob/main/docs/film-harness.md)",
    );
    expect(byId.get("refmods-guide").body).toContain(
      "](https://github.com/SceneWorks/SceneWorks/blob/main/docs/mcp-server.md#refmods)",
    );
  });

  it("claims no context, so the page topics keep theirs", () => {
    expect(Object.values(contexts).filter((claim) => Object.keys(GUIDE_FILES).includes(claim.topic))).toEqual([]);
  });

  it("keeps the standalone guide modules the dialogs import", () => {
    expect(pluginModule("virtual:refmod-guide").refModGuide).toBe(readFileSync(join(REPO, "docs/refmods.md"), "utf8"));
    const editor = pluginModule("virtual:editor-guides");
    expect(editor.operatorGuide).toBe(readFileSync(join(REPO, "docs/film-editor.md"), "utf8"));
    expect(editor.scriptGuide).toBe(readFileSync(join(REPO, "docs/film-script-writing.md"), "utf8"));
  });
});

function sourceFiles(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return entry.name === "testUtils" ? [] : sourceFiles(path);
    return /\.(jsx?|tsx?)$/.test(entry.name) && !/\.test\./.test(entry.name) ? [path] : [];
  });
}

describe("RefModGuideLink sections (SW-7494)", () => {
  const anchors = new Set(
    guideSections(readFileSync(join(REPO, "docs/refmods.md"), "utf8")).flatMap((section) => section.anchors),
  );

  it("resolves every section literal in src", () => {
    const literals = [];
    for (const file of sourceFiles(SRC).filter((path) => /RefMod/.test(path))) {
      const text = readFileSync(file, "utf8");
      // <RefModGuideLink section="x">, and the props the studios forward to it:
      // guideSection="x", guide="x" on a RefMod composition row, and a `guideSection = "x"` default.
      for (const match of text.matchAll(/(?:\bsection|\bguideSection|\bguide)\s*=\s*"([a-z0-9-]+)"/g)) {
        literals.push([file.slice(SRC.length + 1), match[1]]);
      }
    }
    expect(literals.length).toBeGreaterThan(15);
    for (const [file, section] of literals) expect(anchors.has(section), `${file}: ${section}`).toBe(true);
  });
});

describe("Prompt Guides topic (SW-7494)", () => {
  const index = buildPromptGuideIndex(REPO, join(REPO, "apps/web"));
  const files = readdirSync(join(REPO, "apps/web/public/prompt-guides")).filter((name) => name.endsWith(".md"));
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    global.fetch = vi.fn(() => Promise.resolve({ ok: true, status: 200, text: () => Promise.resolve("## Tips\n\nBe concrete.") }));
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
    vi.restoreAllMocks();
  });

  it("indexes every guide file, including the generic, refine and PiD guides", () => {
    expect(index.map((guide) => guide.path).sort()).toEqual(files.map((name) => `/prompt-guides/${name}`).sort());
    for (const name of ["generic-image", "generic-video", "generic-audio", "prompt-refine", "pid"]) {
      expect(index.some((guide) => guide.path === `/prompt-guides/${name}.md`), name).toBe(true);
    }
    // Titles come from the manifests, not the file name.
    expect(index.find((guide) => guide.path === "/prompt-guides/anima.md").title).toBe("Anima Prompt Guide");
  });

  it("lists every guide and opens one in the shared prompt-guide modal", async () => {
    await act(async () => root.render(<PromptGuideList />));
    const buttons = [...container.querySelectorAll(".help-guide-list button")];
    expect(buttons).toHaveLength(index.length);
    await click(buttons.find((button) => button.textContent === "Anima Prompt Guide"));
    await settle({ delayMs: 20 });
    expect(global.fetch.mock.calls.some(([url]) => String(url).includes("/prompt-guides/anima.md"))).toBe(true);
    const modal = document.querySelector(".prompt-guide-modal");
    expect(modal.textContent).toContain("Anima Prompt Guide");
    expect(modal.textContent).toContain("Be concrete.");
  });
});
