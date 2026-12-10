// Node-only (SW-7493): the integrity checks that read app source rather than topic files.
// Used by helpIntegrity.test.js; never import it from app code (it is skipped by the scan).
//
//   - help targets: every literal `<HelpLink topic=… anchor=…>` and `<InfoTip help="topic#anchor">`
//     must name an existing topic and anchor. A target the scan cannot read (an expression, a
//     spread, an unparsable tag) and any use of HelpLink / InfoTip other than as a JSX tag (a
//     component passed as a value, a member access) is listed by `reviewedHelpTargetUses`, which
//     the integrity test compares with its reviewed list;
//   - sub-view declarations (`*.help.js`): well formed, one per mode and page, on a real page,
//     each value claimed by a topic, and every `appliesTo` sub-view claim names a declared value;
//   - `useHelpSubView` calls: each passes a declaration imported from a `*.help.js` file, and each
//     declaration is passed by at least one call.
import { readdirSync, readFileSync } from "node:fs";
import { join, posix, sep } from "node:path";
import { HELP_MODES, parseAppliesTo } from "./helpContext.js";

const FACET = /^[A-Za-z][A-Za-z0-9_-]*$/;
const FACET_VALUE = /^[A-Za-z0-9_.-]+$/;
const SUB_VIEW = /^([A-Za-z][A-Za-z0-9_-]*)=([A-Za-z0-9_.-]+)$/;

// The help components and the file that defines each.
const HELP_COMPONENTS = Object.freeze({ HelpLink: "src/help/HelpLink.jsx", InfoTip: "src/components/InfoTip.jsx" });
const SELF = "src/help/helpSourceChecks.js";

// App source files under `root` (apps/web/src), without tests, test support and this file, as
// `[{ path, text }]` with `path` relative to apps/web and forward slashes.
export function readAppSourceFiles(root) {
  return readdirSync(root, { recursive: true })
    .map(String)
    .filter((path) => /\.(?:js|jsx)$/.test(path))
    .filter((path) => !/\.test\.|\.testSupport\.|(?:^|[\\/])testUtils[\\/]/.test(path))
    .map((path) => ({ path: `src/${path.split(sep).join("/")}`, text: readFileSync(join(root, path), "utf8") }))
    .filter(({ path }) => path !== SELF);
}

const blank = (text) => text.replace(/[^\n]/g, " ");

// Comments (whole-line `//`, and `/* */` that open a line or follow a `{`) blanked, so usage
// examples in comments are not read. Offsets and line numbers stay intact.
function withoutComments(source) {
  return String(source)
    .replace(/^[ \t]*\/\/.*$/gm, blank)
    .replace(/(?<=^[ \t]*|\{\s*)\/\*[\s\S]*?\*\//gm, blank);
}

const lineAt = (text, index) => text.slice(0, index).split("\n").length;

// `import { a, b as c } from "spec"` -> Map local -> { imported, spec }.
function namedImports(text) {
  const imports = new Map();
  for (const match of text.matchAll(/\bimport\s*\{([^}]*)\}\s*from\s*["']([^"']+)["']/g)) {
    for (const part of match[1].split(",")) {
      const [imported, local = imported] = part.trim().split(/\s+as\s+/).map((name) => name.trim());
      if (imported) imports.set(local, { imported, spec: match[2] });
    }
  }
  return imports;
}

// The end (exclusive) of the string starting at `index`; a template's `${…}` is skipped whole.
function skipString(text, index) {
  const quote = text[index];
  for (let at = index + 1; at < text.length; at += 1) {
    if (text[at] === "\\") at += 1;
    else if (text[at] === quote) return at + 1;
    else if (quote === "`" && text[at] === "$" && text[at + 1] === "{") at = skipBraces(text, at + 1) - 1;
  }
  return text.length;
}

// The end (exclusive) of the `{…}` expression starting at `index`.
function skipBraces(text, index) {
  let depth = 0;
  for (let at = index; at < text.length; at += 1) {
    const char = text[at];
    if (char === "\"" || char === "'" || char === "`") at = skipString(text, at) - 1;
    else if (char === "{") depth += 1;
    else if (char === "}" && (depth -= 1) === 0) return at + 1;
  }
  return text.length;
}

// The attributes of the JSX opening tag whose name ends at `index`: Map name -> { value } for a
// string (or a `{"…"}` literal), { computed: true } for any other expression. `spread` marks a
// `{...props}`; `broken` a tag the reader could not follow (treated as computed by the caller).
function readTag(text, index) {
  const attrs = new Map();
  let spread = false;
  let at = index;
  const skipSpace = () => { while (/\s/.test(text[at] ?? "")) at += 1; };
  while (at < text.length) {
    skipSpace();
    if (text[at] === ">" || (text[at] === "/" && text[at + 1] === ">")) return { attrs, spread, broken: false };
    if (text[at] === "{") {
      const end = skipBraces(text, at);
      if (/^\{\s*\.\.\./.test(text.slice(at, end))) spread = true;
      at = end;
      continue;
    }
    const name = /^[A-Za-z_$][\w$:.-]*/.exec(text.slice(at, at + 200))?.[0];
    if (!name) break;
    at += name.length;
    skipSpace();
    if (text[at] !== "=") {
      attrs.set(name, { value: true });
      continue;
    }
    at += 1;
    skipSpace();
    const quote = text[at];
    if (quote === "\"" || quote === "'") {
      const end = skipString(text, at);
      attrs.set(name, { value: text.slice(at + 1, end - 1) });
      at = end;
    } else if (quote === "{") {
      const end = skipBraces(text, at);
      const literal = /^(?:"([^"\\]*)"|'([^'\\]*)'|`([^`$\\]*)`)$/.exec(text.slice(at + 1, end - 1).trim());
      attrs.set(name, literal ? { value: literal[1] ?? literal[2] ?? literal[3] } : { computed: true });
      at = end;
    } else {
      break;
    }
  }
  return { attrs, spread, broken: true };
}

// Help targets and other uses of the help components in one source file:
//   `{ path, line, component, topic, anchor }`  a literal target the test checks
//   `{ path, line, component, computed: true }` a tag whose target the scan cannot read
//   `{ path, line, component, forwarded: true }` the component used other than as a tag
export function findHelpTargets(source, path) {
  const text = withoutComments(source);
  const imports = namedImports(text);
  const names = new Map(Object.keys(HELP_COMPONENTS).map((name) => [name, name]));
  for (const [local, { imported }] of imports) if (Object.hasOwn(HELP_COMPONENTS, imported)) names.set(local, imported);
  const targets = [];

  for (const [local, component] of names) {
    for (const match of text.matchAll(new RegExp(`<${local}(?=[\\s/>])`, "g"))) {
      const line = lineAt(text, match.index);
      const { attrs, spread, broken } = readTag(text, match.index + 1 + local.length);
      const fields = component === "HelpLink" ? ["topic", "anchor"] : ["help"];
      if (spread || broken || fields.some((field) => attrs.get(field)?.computed)) {
        targets.push({ path, line, component, computed: true });
      } else if (component === "HelpLink") {
        targets.push({ path, line, component, topic: attrs.get("topic")?.value ?? "", anchor: attrs.get("anchor")?.value || null });
      } else if (attrs.has("help")) {
        const [topic, anchor = null] = String(attrs.get("help").value).split("#", 2);
        targets.push({ path, line, component, topic, anchor: anchor || null });
      }
    }
  }

  // Any other mention of a help component (as a value, a parameter, a member) is a forward.
  const code = text
    .replace(/\bimport\s*\{[^}]*\}\s*from\s*["'][^"']+["'];?/g, blank)
    .replace(/(["'])(?:\\.|(?!\1)[^\\\n])*\1|`(?:\\.|[^\\`])*`/g, blank);
  for (const [local, component] of names) {
    for (const match of code.matchAll(new RegExp(`(?<![\\w$])${local}(?![\\w$])`, "g"))) {
      const before = code.slice(Math.max(0, match.index - 40), match.index);
      if (/<\/?\s*$/.test(before)) continue;
      if (path === HELP_COMPONENTS[component] && /\bfunction\s+$/.test(before)) continue;
      targets.push({ path, line: lineAt(code, match.index), component, forwarded: true });
    }
  }
  return targets.sort((a, b) => a.line - b.line);
}

// The uses the scan cannot check, one `<path> <component> computed|forwarded` line per file and
// component, sorted. The integrity test requires this to equal its reviewed list, so a new
// computed target or forwarding wrapper is a visible decision with its own test.
export function reviewedHelpTargetUses(targets) {
  const uses = targets
    .filter((target) => target.computed || target.forwarded)
    .map((target) => `${target.path} ${target.component} ${target.computed ? "computed" : "forwarded"}`);
  return [...new Set(uses)].sort();
}

// Errors for help targets whose topic or anchor does not exist. `topics` maps id -> topic.
export function helpTargetErrors(targets, topics) {
  const errors = [];
  for (const target of targets) {
    if (target.computed || target.forwarded) continue;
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

// `useHelpSubView(<declaration>, …)` calls in one source file: `{ path, line, declaration }`
// with `declaration` named like a declarations entry (`src/<path>.help.js#<export>`), or
// `{ path, line, error }` when the first argument is not a declaration imported from a
// `*.help.js` file.
export function findSubViewCalls(source, path) {
  const text = withoutComments(source);
  const imports = namedImports(text);
  const hooks = ["useHelpSubView", ...[...imports].filter(([, { imported }]) => imported === "useHelpSubView").map(([local]) => local)];
  const calls = [];
  for (const hook of new Set(hooks)) {
    for (const match of text.matchAll(new RegExp(`(?<![\\w$.])(?<!function\\s+)${hook}\\s*\\(\\s*([^,)]*)`, "g"))) {
      const line = lineAt(text, match.index);
      const argument = match[1].trim();
      const from = /^[A-Za-z_$][\w$]*$/.test(argument) ? imports.get(argument) : null;
      if (!from?.spec.endsWith(".help.js")) {
        calls.push({ path, line, error: `${path}:${line}: useHelpSubView must be passed a declaration imported from a *.help.js file, not "${argument}"` });
        continue;
      }
      const file = from.spec.startsWith(".") ? posix.normalize(posix.join(posix.dirname(path), from.spec)) : from.spec;
      calls.push({ path, line, declaration: `${file}#${from.imported}` });
    }
  }
  return calls;
}

// Errors tying calls to declarations: every call passes a known declaration, and every
// declaration is passed by some call.
export function subViewCallErrors(calls, declarations) {
  const known = new Set(declarations.map((entry) => entry.source));
  const used = new Set();
  const errors = [];
  for (const call of calls) {
    if (call.error) errors.push(call.error);
    else if (!known.has(call.declaration)) errors.push(`${call.path}:${call.line}: useHelpSubView is passed ${call.declaration}, which is not a *.help.js declaration`);
    else used.add(call.declaration);
  }
  for (const source of known) {
    if (!used.has(source)) errors.push(`${source}: declared but never passed to useHelpSubView, so the help icon cannot report it`);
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

  // Every declared sub-view needs help (E12): a topic claims it, at an anchor that exists. The
  // runtime still falls back to the page topic (E3); this makes a missing claim fail CI.
  for (const { source, value } of byPage.values()) {
    for (const [facet, values] of Object.entries(value.facets ?? {})) {
      for (const item of Array.isArray(values) ? values : []) {
        const key = `${value.mode}:${value.page}/${facet}=${item}`;
        const claim = corpus.contexts[key];
        if (!claim) {
          errors.push(`${source}: sub-view ${key} has no help section; claim it in a topic's appliesTo ("${key}#<anchor>")`);
          continue;
        }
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
