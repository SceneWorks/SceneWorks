// Node-only (SW-7494): the index behind `virtual:prompt-guides` and the "Prompt Guides" help
// topic. Generated at build time so it stays current without a hand-kept list:
//
//   - every apps/web/public/prompt-guides/*.md is an entry (this includes the generic guides,
//     prompt-refine and pid, which no model's picker references);
//   - its title, source links and the models that use it come from the `ui.promptGuide` metadata
//     in config/manifests/builtin.models.jsonc and config/manifests/registry/specs.json;
//   - a guide no manifest names takes its title from its first heading.
//
// The browser fetches each guide from /prompt-guides/ at runtime (PromptGuideModal), exactly as
// the studios do. Never import this file from app code.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const GUIDE_PREFIX = "/prompt-guides/";

// Every `ui.promptGuide` in a parsed manifest, with the model's label.
function* promptGuides(node, owner = null) {
  if (Array.isArray(node)) {
    for (const item of node) yield* promptGuides(item, owner);
    return;
  }
  if (!node || typeof node !== "object") return;
  const guide = node.ui?.promptGuide;
  if (guide && typeof guide === "object") yield { guide, model: node.ui.label ?? node.name ?? node.id ?? owner };
  for (const value of Object.values(node)) yield* promptGuides(value, node.ui?.label ?? node.name ?? owner);
}

function stripComments(body) {
  // Same scan as scripts/lib/jsonc.mjs, kept local so the web build reads no script.
  let out = "";
  let inString = false;
  for (let index = 0; index < body.length; index += 1) {
    const char = body[index];
    const next = body[index + 1];
    if (inString) {
      out += char;
      if (char === "\\") out += body[++index] ?? "";
      else if (char === '"') inString = false;
    } else if (char === '"') {
      inString = true;
      out += char;
    } else if (char === "/" && next === "/") {
      while (index < body.length && body[index] !== "\n") index += 1;
      out += "\n";
    } else if (char === "/" && next === "*") {
      index += 2;
      while (index < body.length && !(body[index] === "*" && body[index + 1] === "/")) index += 1;
      index += 1;
    } else {
      out += char;
    }
  }
  return out;
}

const MANIFESTS = ["config/manifests/builtin.models.jsonc", "config/manifests/registry/specs.json"];

// The guide folder is `<webRoot>/public/prompt-guides`, taken from the web app's own directory:
// in the dev container apps/web is mounted at /app, so it cannot be derived from `repoRoot`.
const guidesDir = (webRoot) => join(webRoot, "public/prompt-guides");

// Files the index is built from, for the bundler's watcher (files, never the directory).
export function promptGuideInputs(repoRoot, webRoot) {
  const guides = readdirSync(guidesDir(webRoot)).filter((name) => name.endsWith(".md")).map((name) => join(guidesDir(webRoot), name));
  return [...MANIFESTS.map((manifest) => join(repoRoot, manifest)).filter((file) => existsSync(file)), ...guides];
}

// `repoRoot` holds `config/manifests`; `webRoot` is apps/web. Returns
// `[{ path, title, models, sources }]` sorted by title.
export function buildPromptGuideIndex(repoRoot, webRoot) {
  const dir = guidesDir(webRoot);
  const byPath = new Map();
  for (const name of readdirSync(dir).filter((file) => file.endsWith(".md")).sort()) {
    const text = readFileSync(join(dir, name), "utf8");
    const heading = /^#\s+(.+)$/m.exec(text)?.[1].trim();
    byPath.set(`${GUIDE_PREFIX}${name}`, { path: `${GUIDE_PREFIX}${name}`, title: heading || name, models: new Set(), sources: [], named: false });
  }
  for (const manifest of MANIFESTS) {
    const file = join(repoRoot, manifest);
    if (!existsSync(file)) continue;
    const parsed = JSON.parse(stripComments(readFileSync(file, "utf8")));
    for (const { guide, model } of promptGuides(parsed)) {
      if (typeof guide.path !== "string") continue;
      const entry = byPath.get(guide.path);
      if (!entry) throw new Error(`${manifest}: ${model ?? "a model"} names prompt guide ${guide.path}, which is not in apps/web/public${GUIDE_PREFIX}`);
      if (!entry.named && guide.title) {
        entry.title = guide.title;
        entry.named = true;
      }
      if (!entry.sources.length && Array.isArray(guide.sources)) entry.sources = guide.sources;
      if (model) entry.models.add(model);
    }
  }
  return [...byPath.values()]
    .map(({ path, title, models, sources }) => ({ path, title, models: [...models].sort(), sources }))
    .sort((a, b) => a.title.localeCompare(b.title) || a.path.localeCompare(b.path));
}
