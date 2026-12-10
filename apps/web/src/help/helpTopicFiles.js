// Node-only (SW-7491): lists and reads the help topic files for the build plugin
// (vite-plugin-editor-guides.js) and the integrity test, so both see the same set. Never
// import it from app code.
import { readdirSync, readFileSync } from "node:fs";
import { join, sep } from "node:path";

// Topic files under `root` (docs/help), as `[{ path, file }]`: `path` is relative with forward
// slashes, `file` is absolute. docs/help/README.md is the authoring guide, not a topic.
export function helpTopicFiles(root) {
  return readdirSync(root, { recursive: true })
    .map(String)
    .filter((path) => path.endsWith(".md") && path !== "README.md")
    .map((path) => ({ path: path.split(sep).join("/"), file: join(root, path) }));
}

// The same files with their text, ready for buildHelpCorpus.
export function readHelpTopicFiles(root) {
  return helpTopicFiles(root).map(({ path, file }) => ({ path, file, text: readFileSync(file, "utf8") }));
}
