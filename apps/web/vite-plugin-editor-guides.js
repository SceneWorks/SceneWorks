import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { readHelpTopicFiles } from "./src/help/helpTopicFiles.js";
import { externalGuideFiles } from "./src/help/externalGuides.js";
import { buildPromptGuideIndex, promptGuideInputs } from "./src/help/promptGuideIndex.js";
import { buildHelpCorpus } from "./src/help/topicFormat.js";

// Bundle only these first-party documents as in-app help. Do not expose the repository docs
// directory through the development server's filesystem allow-list.
//
// - `virtual:editor-guides`: the Film Editor's script and operator guides.
// - `virtual:refmod-guide` (SW-6062): the RefMod user guide, which Training Studio and Video Studio
//   load on demand (a dynamic import, so it never joins a route's static closure).
// - `virtual:help-topics` (SW-7491): every help topic under docs/help/<group>/, parsed and
//   validated by src/help/topicFormat.js. Exports `topics` (front matter, headings, anchors and
//   Markdown body per topic) and `contexts` (context key -> { topic, anchor }). Any topic error
//   fails the build with a file-and-line message. Only the lazy Help screen imports it. Also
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
const PROMPT_GUIDES_MODULE = "virtual:prompt-guides";
// `config/manifests` sits two levels above apps/web (in the dev container, above /app).
const webRoot = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(webRoot, "../..");

export default function editorGuidesPlugin({ helpRoot = docs("help") } = {}) {
  return {
    name: "editor-guides",
    resolveId(source) {
      return Object.hasOwn(modules, source) || source === HELP_MODULE || source === PROMPT_GUIDES_MODULE ? `\0${source}` : null;
    },
    load(source) {
      const id = source.startsWith("\0") ? source.slice(1) : "";
      if (id === HELP_MODULE) {
        const files = readHelpTopicFiles(helpRoot);
        const external = externalGuideFiles(docs(""), helpRoot);
        for (const { file } of files) this.addWatchFile(file);
        for (const file of external.watch) this.addWatchFile(file);
        const { topics, contexts, errors } = buildHelpCorpus([...files, ...external.files]);
        if (errors.length) {
          throw new Error(`Help topics have ${errors.length} error(s) (see docs/help/README.md):\n${errors.join("\n")}`);
        }
        return `export const topics = ${JSON.stringify(topics)};\nexport const contexts = ${JSON.stringify(contexts)};`;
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
