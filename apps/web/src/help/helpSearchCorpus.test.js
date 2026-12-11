// SW-F404 — the lazy search (the topic index plus the built search shards) ranks exactly as
// search over whole topics does, on the repository's own help corpus.

import { describe, expect, it } from "vitest";
import editorGuidesPlugin from "../../vite-plugin-editor-guides.js";
import { searchHelp } from "./helpSearch.js";
import { createHelpSearch } from "./helpSearchCorpus.js";

// Evaluate a generated module; its `() => import("virtual:...")` loaders load that module from
// the same plugin.
const plugin = editorGuidesPlugin();
function evaluate(id) {
  const code = plugin.load.call({ addWatchFile() {} }, plugin.resolveId(id));
  const exports = {};
  new Function("exports", "load", code.replace(/export const (\w+) =/g, "exports.$1 =").replace(/\(\) => import\(/g, "() => load("))(
    exports,
    async (child) => evaluate(child),
  );
  return exports;
}

describe("lazy help search parity (SW-F404)", () => {
  it.each(["qant tier", "quant tier", "back to the page", "lora", "clear compl", "memory"])("ranks %j as whole-topic search does", async (query) => {
    const { topics, bodies, searchShards } = evaluate("virtual:help-topics");
    const fullTopics = await Promise.all(topics.map(async (topic) => ({ ...topic, body: (await bodies[topic.id]()).body })));
    const search = await createHelpSearch(topics, searchShards);
    const results = search(query);
    expect(results.length).toBeGreaterThan(0);
    expect(results).toEqual(searchHelp(fullTopics, query));
  });

  it("finds the glossary's Quant tier section for the typo \"qant tier\"", async () => {
    const { topics, searchShards } = evaluate("virtual:help-topics");
    const search = await createHelpSearch(topics, searchShards);
    expect(search("qant tier").slice(0, 3)).toContainEqual(expect.objectContaining({ topic: "glossary", heading: "Quant tier" }));
  });
});
