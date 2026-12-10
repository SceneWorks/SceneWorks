// Node-only (SW-7494): the repository guides that are also help topics, served from their own
// files (docs/refmods.md, docs/film-editor.md, docs/film-script-writing.md) with no copy.
//
// Those files are read on GitHub and by the Video Editor "Guides" dialog and the RefMod guide
// dialog, so they carry no help front matter. Their help metadata lives in the sidecar
// docs/help/external-guides.json, one entry per guide:
//
//   { "file": "refmods.md", "group": "concepts", "id": "refmods", "title": ..., "kind": ...,
//     "summary": ..., "keywords": [...], "related": [...], "appliesTo": [...], "order": 40 }
//
// `externalGuideFiles` turns each entry into the `{ path, text, label, lineOffset }` record
// buildHelpCorpus reads: front matter built from the sidecar, then the guide's own text with its
// H1 blanked (the title comes from front matter; blanking keeps every line number) and its
// relative links to other docs rewritten for the app. Never import it from app code.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

export const EXTERNAL_GUIDES_SIDECAR = "external-guides.json";

const FIELDS = ["id", "title", "kind", "summary", "keywords", "related", "appliesTo", "order"];
const ENTRY_KEYS = new Set(["file", "group", ...FIELDS]);
const GITHUB_DOCS = "https://github.com/SceneWorks/SceneWorks/blob/main/docs/";
// A relative link to another Markdown doc, `x.md` or `./x.md`, with an optional anchor. A target
// with a URL scheme (`https://...`) has a colon and never matches; `../x.md` is left alone.
const DOC_LINK = /\]\((?:\.\/)?(?!\.\.\/)([^)\s#:]+\.md)(#[^)\s]*)?\)/g;

function frontMatter(entry) {
  const lines = ["---"];
  for (const key of FIELDS) {
    const value = entry[key];
    if (value === undefined) continue;
    if (Array.isArray(value)) lines.push(`${key}: [${value.map((item) => JSON.stringify(item)).join(", ")}]`);
    else lines.push(`${key}: ${typeof value === "string" ? JSON.stringify(value) : value}`);
  }
  lines.push("---");
  return lines.join("\n");
}

// A guide's Markdown as a help topic body. `ids` maps a doc file name to its topic id.
export function externalGuideBody(markdown, ids) {
  let fence = null; // the open code fence's marker character, "`" or "~"
  let titleBlanked = false;
  return String(markdown)
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((line) => {
      const marker = /^(`{3,}|~{3,})/.exec(line.trim())?.[1][0];
      if (marker && (!fence || fence === marker)) {
        fence = fence ? null : marker;
        return line;
      }
      if (fence) return line;
      if (!titleBlanked && /^#\s/.test(line)) {
        titleBlanked = true;
        return "";
      }
      // Inline code spans (odd segments after splitting on backticks) are shown, not linked.
      return line
        .split(/(`[^`]*`)/)
        .map((part, index) =>
          index % 2
            ? part
            : part.replace(DOC_LINK, (_, doc, hash = "") =>
                Object.hasOwn(ids, doc) ? `](help:${ids[doc]}${hash})` : `](${GITHUB_DOCS}${doc}${hash})`,
              ),
        )
        .join("");
    })
    .join("\n");
}

// `docsRoot` is the repository docs directory; `helpRoot` is docs/help. Returns the records for
// buildHelpCorpus, plus the absolute paths to watch. A missing sidecar means no external guides.
export function externalGuideFiles(docsRoot, helpRoot) {
  const sidecar = join(helpRoot, EXTERNAL_GUIDES_SIDECAR);
  if (!existsSync(sidecar)) return { files: [], watch: [] };
  const label = `docs/help/${EXTERNAL_GUIDES_SIDECAR}`;
  let entries;
  try {
    entries = JSON.parse(readFileSync(sidecar, "utf8")).guides;
  } catch (error) {
    throw new Error(`${label}: ${error.message}`);
  }
  if (!Array.isArray(entries)) throw new Error(`${label}: expected { "guides": [ ... ] }`);
  const ids = Object.fromEntries(entries.map((entry) => [entry.file, entry.id]));
  const watch = [sidecar];
  const files = entries.map((entry) => {
    if (typeof entry.file !== "string" || typeof entry.group !== "string") {
      throw new Error(`${label}: every guide needs a "file" and a "group" (docs/help/<group>/)`);
    }
    const unknown = Object.keys(entry).filter((key) => !ENTRY_KEYS.has(key));
    if (unknown.length) throw new Error(`${label}: ${entry.file} has unknown field(s) ${unknown.join(", ")}`);
    const file = join(docsRoot, entry.file);
    watch.push(file);
    const head = frontMatter(entry);
    return {
      path: `${entry.group}/${entry.file}`,
      file,
      label: `docs/${entry.file}`,
      lineOffset: head.split("\n").length,
      text: `${head}\n${externalGuideBody(readFileSync(file, "utf8"), ids)}`,
    };
  });
  return { files, watch };
}
