import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { readHelpTopicFiles } from "./src/help/helpTopicFiles.js";
import { externalGuideFiles } from "./src/help/externalGuides.js";
import { buildPromptGuideIndex, promptGuideInputs } from "./src/help/promptGuideIndex.js";
import { splitSections } from "./src/help/helpSections.js";
import { buildHelpCorpus } from "./src/help/topicFormat.js";

// Bundle only these first-party documents as in-app help. Do not expose the repository docs
// directory through the development server's filesystem allow-list.
//
// - `virtual:editor-guides`: the Film Editor's script and operator guides.
// - `virtual:refmod-guide` (SW-6062): the RefMod user guide, which Training Studio and Video Studio
//   load on demand (a dynamic import, so it never joins a route's static closure).
// - `virtual:help-topics` (SW-7491): every help topic under docs/help/<group>/, parsed and
//   validated by src/help/topicFormat.js. Any topic error fails the build with a file-and-line
//   message. Only the lazy Help screen imports it. Exports `topics` (each topic's front matter,
//   headings and anchors: everything but its body), `contexts` (context key -> { topic, anchor }),
//   `bodies` (topic id -> a loader of that topic's `virtual:help-body-<id>` module, which exports
//   its Markdown `body`) and `searchShards` (loaders of the `virtual:help-search-<n>` modules,
//   which export `sections`: `[topicId, splitSections(body)]` per topic, src/help/helpSections.js).
//   Each body and each search shard is its own lazy chunk, so the Help screen's chunk holds no
//   topic text and no chunk grows with the whole corpus (SW-F404). Also
//   includes the repository guides docs/refmods.md, docs/film-editor.md and
//   docs/film-script-writing.md (SW-7494), served from those same files with their help metadata
//   in docs/help/external-guides.json (src/help/externalGuides.js); the two modules above stay.
// - `virtual:prompt-guides` (SW-7494): the index of every apps/web/public/prompt-guides/*.md with
//   its manifest title, sources and models (src/help/promptGuideIndex.js). Only the lazy Help
//   screen imports it; the guides themselves are fetched at runtime.
// Resolved from this file's path, not a `new URL()` template literal: under vitest, Vite
// rewrites that pattern into a glob over the whole docs directory.
const docs = (path) => resolve(dirname(fileURLToPath(import.meta.url)), "../../docs", path);
const modules = {
  "virtual:editor-guides": {
    scriptGuide: docs("film-script-writing.md"),
    operatorGuide: docs("film-editor.md"),
  },
  "virtual:refmod-guide": {
    refModGuide: docs("refmods.md"),
  },
};
const HELP_MODULE = "virtual:help-topics";
const HELP_BODY = "virtual:help-body-";
const HELP_SEARCH = "virtual:help-search-";
// A search shard closes once it holds this many characters of section JSON (about 40 KB Brotli),
// so new topics add shards rather than growing one chunk past its budget.
const SEARCH_SHARD_CHARS = 160_000;
const PROMPT_GUIDES_MODULE = "virtual:prompt-guides";
// `config/manifests` sits two levels above apps/web (in the dev container, above /app).
const webRoot = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(webRoot, "../..");

// Topics in corpus order -> search shards of `[topicId, parts]`; a topic is never split.
function searchShards(topics) {
  const shards = [[]];
  let size = 0;
  for (const topic of topics) {
    const entry = [topic.id, splitSections(topic.body)];
    const length = JSON.stringify(entry).length;
    if (size && size + length > SEARCH_SHARD_CHARS) {
      shards.push([]);
      size = 0;
    }
    shards.at(-1).push(entry);
    size += length;
  }
  return shards;
}

function helpTopicsModule({ topics, contexts, shards }) {
  const meta = topics.map(({ body: _body, ...topic }) => topic);
  const load = (id) => `() => import(${JSON.stringify(id)})`;
  return [
    `export const topics = ${JSON.stringify(meta)};`,
    `export const contexts = ${JSON.stringify(contexts)};`,
    "export const bodies = {",
    ...topics.map((topic) => `  ${JSON.stringify(topic.id)}: ${load(`${HELP_BODY}${topic.id}`)},`),
    "};",
    "export const searchShards = [",
    ...shards.map((_, index) => `  ${load(`${HELP_SEARCH}${index}`)},`),
    "];",
  ].join("\n");
}

export default function editorGuidesPlugin({ helpRoot = docs("help") } = {}) {
  // The parsed corpus, reused while the files are unchanged: every body and search shard module
  // is cut from it.
  let cache = { key: null, help: null };
  function readHelp(context) {
    const files = readHelpTopicFiles(helpRoot);
    const external = externalGuideFiles(docs(""), helpRoot);
    for (const { file } of files) context.addWatchFile(file);
    for (const file of external.watch) context.addWatchFile(file);
    const inputs = [...files, ...external.files];
    const key = JSON.stringify(inputs.map(({ path, text }) => [path, text]));
    if (cache.key !== key) {
      const { topics, contexts, errors } = buildHelpCorpus(inputs);
      if (errors.length) {
        throw new Error(`Help topics have ${errors.length} error(s) (see docs/help/README.md):\n${errors.join("\n")}`);
      }
      const bodies = new Map(topics.map((topic) => [topic.id, topic.body]));
      cache = { key, help: { topics, contexts, bodies, shards: searchShards(topics) } };
    }
    return cache.help;
  }

  return {
    name: "editor-guides",
    resolveId(source) {
      const known = Object.hasOwn(modules, source) || source === HELP_MODULE || source === PROMPT_GUIDES_MODULE
        || source.startsWith(HELP_BODY) || source.startsWith(HELP_SEARCH);
      return known ? `\0${source}` : null;
    },
    load(source) {
      const id = source.startsWith("\0") ? source.slice(1) : "";
      if (id === HELP_MODULE) return helpTopicsModule(readHelp(this));
      if (id.startsWith(HELP_BODY)) {
        const body = readHelp(this).bodies.get(id.slice(HELP_BODY.length));
        if (body === undefined) throw new Error(`${id}: no help topic has this id`);
        return `export const body = ${JSON.stringify(body)};`;
      }
      if (id.startsWith(HELP_SEARCH)) {
        const shard = readHelp(this).shards[Number(id.slice(HELP_SEARCH.length))];
        if (!shard) throw new Error(`${id}: no such help search shard`);
        return `export const sections = ${JSON.stringify(shard)};`;
      }
      if (id === PROMPT_GUIDES_MODULE) {
        for (const file of promptGuideInputs(repoRoot, webRoot)) this.addWatchFile(file);
        return `export const promptGuides = ${JSON.stringify(buildPromptGuideIndex(repoRoot, webRoot))};`;
      }
      if (!Object.hasOwn(modules, id)) return null;
      const files = modules[id];
      return Object.entries(files).map(([name, path]) => {
        this.addWatchFile(path);
        return `export const ${name} = ${JSON.stringify(readFileSync(path, "utf8"))};`;
      }).join("\n");
    },
  };
}
