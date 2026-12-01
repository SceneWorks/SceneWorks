import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

// Bundle only these first-party documents as in-app help. Do not expose the repository docs
// directory through the development server's filesystem allow-list.
//
// - `virtual:editor-guides`: the Film Editor's script and operator guides.
// - `virtual:refmod-guide` (SW-6062): the RefMod user guide, which Training Studio and Video Studio
//   load on demand (a dynamic import, so it never joins a route's static closure).
const docs = (path) => fileURLToPath(new URL(`../../docs/${path}`, import.meta.url));
const modules = {
  "virtual:editor-guides": {
    scriptGuide: docs("film-script-writing.md"),
    operatorGuide: docs("film-editor.md"),
  },
  "virtual:refmod-guide": {
    refModGuide: docs("refmods.md"),
  },
};

export default function editorGuidesPlugin() {
  return {
    name: "editor-guides",
    resolveId(source) { return Object.hasOwn(modules, source) ? `\0${source}` : null; },
    load(source) {
      const id = source.startsWith("\0") ? source.slice(1) : "";
      if (!Object.hasOwn(modules, id)) return null;
      const files = modules[id];
      return Object.entries(files).map(([name, path]) => {
        this.addWatchFile(path);
        return `export const ${name} = ${JSON.stringify(readFileSync(path, "utf8"))};`;
      }).join("\n");
    },
  };
}
