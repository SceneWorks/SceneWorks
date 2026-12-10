// Node-only (SW-7493): the integrity checks that read app source rather than topic files.
// Used by helpIntegrity.test.js; never import it from app code.
//
//   - help targets: every literal `<HelpLink topic=… anchor=…>` and `<InfoTip help="topic#anchor">`
//     must name an existing topic and anchor;
//   - sub-view declarations (`*.help.js`): well formed, one per mode and page, on a real page,
//     and every `appliesTo` sub-view claim names a facet value some declaration lists.
import { readdirSync, readFileSync } from "node:fs";
import { join, sep } from "node:path";
import { HELP_MODES, parseAppliesTo } from "./helpContext.js";

const FACET = /^[A-Za-z][A-Za-z0-9_-]*$/;
const FACET_VALUE = /^[A-Za-z0-9_.-]+$/;
const SUB_VIEW = /^([A-Za-z][A-Za-z0-9_-]*)=([A-Za-z0-9_.-]+)$/;

// App source files under `root` (apps/web/src), without tests and test support, as
// `[{ path, text }]` with `path` relative to apps/web and forward slashes.
export function readAppSourceFiles(root) {
  return readdirSync(root, { recursive: true })
    .map(String)
    .filter((path) => /\.(?:js|jsx)$/.test(path))
    .filter((path) => !/\.test\.|\.testSupport\.|(?:^|[\\/])testUtils[\\/]/.test(path))
    .map((path) => ({ path: `src/${path.split(sep).join("/")}`, text: readFileSync(join(root, path), "utf8") }));
}

// The opening tag that starts at `start` (`<Name …>` or `<Name … />`), skipping `>` inside
// `{…}` expressions and quoted strings.
function openingTag(text, start) {
  let depth = 0;
  let quote = null;
  for (let index = start + 1; index < text.length; index += 1) {
    const char = text[index];
    if (quote) {
      if (char === "\\") index += 1;
      else if (char === quote) quote = null;
    } else if (char === "\"" || char === "'" || char === "`") quote = char;
    else if (char === "{") depth += 1;
    else if (char === "}") depth -= 1;
    else if (char === ">" && depth === 0) return text.slice(start, index + 1);
  }
  return text.slice(start);
}

// `name="…"`, `name='…'`, `name={"…"}` or a template without `${` -> the string; any other
// expression -> { computed: true }; absent -> null.
function attribute(tag, name) {
  const match = new RegExp(`\\s${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|\\{\\s*(?:"([^"]*)"|'([^']*)'|\`([^\`$]*)\`)\\s*\\}|(\\{))`).exec(tag);
  if (!match) return null;
  if (match[6]) return { computed: true };
  return { value: match.slice(1, 6).find((part) => part !== undefined) };
}

// Help targets written in one source file: `[{ path, line, component, topic, anchor }]`, or
// `{ …, computed: true }` for a target the scan cannot read (an expression).
// Comments (whole-line `//` and `/* */` that open a line or a JSX `{`) are blanked first, so
// usage examples in comments are not read as targets. Line numbers stay intact.
export function findHelpTargets(source, path) {
  const blank = (comment) => comment.replace(/[^\n]/g, " ");
  const text = String(source)
    .replace(/^[ \t]*\/\/.*$/gm, blank)
    .replace(/(?<=^[ \t]*|\{\s*)\/\*[\s\S]*?\*\//gm, blank);
  const targets = [];
  for (const match of text.matchAll(/<(HelpLink|InfoTip)\b/g)) {
    const tag = openingTag(text, match.index);
    const line = text.slice(0, match.index).split("\n").length;
    const component = match[1];
    if (component === "HelpLink") {
      const topic = attribute(tag, "topic");
      const anchor = attribute(tag, "anchor");
      if (topic?.computed || anchor?.computed) targets.push({ path, line, component, computed: true });
      else targets.push({ path, line, component, topic: topic?.value ?? "", anchor: anchor?.value || null });
    } else {
      const help = attribute(tag, "help");
      if (!help) continue;
      if (help.computed) targets.push({ path, line, component, computed: true });
      else {
        const [topic, anchor = null] = help.value.split("#", 2);
        targets.push({ path, line, component, topic, anchor: anchor || null });
      }
    }
  }
  return targets;
}

// Errors for help targets whose topic or anchor does not exist. `topics` maps id -> topic.
// Computed targets are skipped: their owner tests them (docs/help/README.md).
export function helpTargetErrors(targets, topics) {
  const errors = [];
  for (const target of targets) {
    if (target.computed) continue;
    const where = `${target.path}:${target.line}`;
    const label = `${target.component} target "${target.topic}${target.anchor ? `#${target.anchor}` : ""}"`;
    const topic = topics.get(target.topic);
    if (!topic) errors.push(`${where}: ${label} points at missing topic "${target.topic}"`);
    else if (target.anchor && !topic.anchors.includes(target.anchor)) {
      errors.push(`${where}: ${label} points at missing anchor "${target.anchor}" in "${topic.id}"`);
    }
  }
  return errors;
}

// Errors for sub-view declarations and the topic claims that use them.
//   declarations  `[{ source, value }]`: every export of every `*.help.js` file
//   corpus        buildHelpCorpus output (`topics`, `contexts`)
//   pages         `{ advanced: [ids], simple: [ids] }`: the pages a declaration may name
export function subViewErrors({ declarations, corpus, pages }) {
  const errors = [];
  const byPage = new Map();
  for (const { source, value } of declarations) {
    const where = source;
    if (!value || typeof value !== "object" || !value.facets || typeof value.facets !== "object") {
      errors.push(`${where}: a *.help.js export must be { mode, page, facets: { <facet>: [<value>, …] } }`);
      continue;
    }
    const { mode, page, facets } = value;
    if (!HELP_MODES.includes(mode)) errors.push(`${where}: mode "${mode}" must be one of ${HELP_MODES.join(", ")}`);
    else if (!pages[mode]?.includes(page)) errors.push(`${where}: page "${page}" is not a page id in the ${mode} UI`);
    const key = `${mode}:${page}`;
    if (byPage.has(key)) errors.push(`${where}: ${key} is already declared in ${byPage.get(key).source}`);
    else byPage.set(key, { source, value });
    const entries = Object.entries(facets);
    if (!entries.length) errors.push(`${where}: facets is empty`);
    for (const [facet, values] of entries) {
      if (!FACET.test(facet)) errors.push(`${where}: facet "${facet}" must match ${FACET}`);
      if (!Array.isArray(values) || !values.length) {
        errors.push(`${where}: facet "${facet}" needs a non-empty list of values`);
        continue;
      }
      if (new Set(values).size !== values.length) errors.push(`${where}: facet "${facet}" lists a value twice`);
      for (const item of values) {
        if (typeof item !== "string" || !FACET_VALUE.test(item)) errors.push(`${where}: ${facet} value "${item}" must be a string matching ${FACET_VALUE}`);
      }
    }
  }

  const topics = new Map(corpus.topics.map((topic) => [topic.id, topic]));
  for (const topic of corpus.topics) {
    const file = `docs/help/${topic.path}`;
    for (const entry of topic.appliesTo) {
      const claim = parseAppliesTo(entry);
      if (!claim?.subView) continue;
      const parts = SUB_VIEW.exec(claim.subView);
      const declared = byPage.get(`${claim.mode}:${claim.page}`)?.value;
      if (!parts) errors.push(`${file}: appliesTo "${entry}" sub-view must be <facet>=<value>`);
      else if (!declared?.facets?.[parts[1]]?.includes?.(parts[2])) {
        errors.push(`${file}: appliesTo "${entry}" names sub-view ${claim.subView}, which no *.help.js declaration lists for ${claim.mode}:${claim.page}`);
      }
    }
  }

  // Every declared sub-view that a topic maps must land on an anchor that exists.
  for (const { source, value } of byPage.values()) {
    for (const [facet, values] of Object.entries(value.facets ?? {})) {
      for (const item of Array.isArray(values) ? values : []) {
        const key = `${value.mode}:${value.page}/${facet}=${item}`;
        const claim = corpus.contexts[key];
        if (!claim) continue;
        const topic = topics.get(claim.topic);
        if (!topic) errors.push(`${source}: ${key} maps to missing topic "${claim.topic}"`);
        else if (claim.anchor && !topic.anchors.includes(claim.anchor)) {
          errors.push(`${source}: ${key} maps to missing anchor "${claim.anchor}" in "${topic.id}"`);
        }
      }
    }
  }
  return errors;
}

// `import.meta.glob("../**/*.help.js", { eager: true })` from src/help -> the `declarations`
// list subViewErrors reads, one entry per export, named `src/<path>#<export>`.
export function declarationsFromModules(modules) {
  return Object.entries(modules).flatMap(([file, module]) =>
    Object.entries(module).map(([name, value]) => ({ source: `${file.replace(/^\.\.\//, "src/")}#${name}`, value })));
}
