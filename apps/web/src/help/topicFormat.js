// Help topic files: front-matter parsing and corpus validation (SW-7491).
//
// One implementation serves the build (vite-plugin-editor-guides.js turns `docs/help/**.md`
// into `virtual:help-topics` and fails the build on any error) and the integrity test, so the
// rules the authoring guide (docs/help/README.md) states are enforced in exactly one place.
//
// Front matter is a strict YAML subset with no parser dependency:
//
//   ---
//   id: image-studio
//   title: Image Studio
//   kind: page
//   summary: Generate still images from a prompt, an edit request or a character.
//   keywords: [image, text to image, generate]
//   related: [quant-tiers]
//   appliesTo:
//     - advanced:Image
//     - simple:image#simple-ui
//   ---
//
// A value is plain text or a JSON double-quoted string. A list is `[a, b]` on one line or one
// `- item` per line. Plain text may not contain `: ` or ` #` or start with a YAML indicator,
// so every file stays valid YAML and GitHub renders its front matter as a table.

import { headingAnchor } from "./helpSlug.js";
import { isTopicId, parseAppLink, parseAppliesTo, parseHelpLink } from "./helpContext.js";

export const HELP_KINDS = Object.freeze(["concept", "page", "sub-view", "task", "reference"]);

// Topic tree groups, in display order, keyed by the topic's top-level folder under docs/help/.
export const HELP_GROUPS = Object.freeze([
  { folder: "getting-started", label: "Getting started" },
  { folder: "concepts", label: "Concepts" },
  { folder: "pages", label: "Pages" },
  { folder: "reference", label: "Reference" },
]);

// The topic Help home's "Getting started" entry opens.
export const GETTING_STARTED_TOPIC = "getting-started";

const REQUIRED = ["id", "title", "kind", "summary", "keywords", "related", "appliesTo"];
const LISTS = new Set(["keywords", "related", "appliesTo"]);
const OPTIONAL = ["order"];
const KNOWN = new Set([...REQUIRED, ...OPTIONAL]);
const DEFAULT_ORDER = 1000;

const HEADING = /^(#{1,6})\s+(.*)$/;
const FENCE = /^```/;
const LINK = /\[([^\]]+)\]\(([^)\s]+)\)/g;
const PLAIN_FORBIDDEN = /(?:: |\s#)/;
const PLAIN_LEADING = /^[[\]{}&*!|>'"%@`,?:-]/;

function scalar(raw, where, errors) {
  const text = raw.trim();
  if (text.startsWith('"')) {
    try {
      const value = JSON.parse(text);
      if (typeof value === "string") return value;
    } catch {
      // Reported below.
    }
    errors.push(`${where}: a quoted value must be one JSON double-quoted string`);
    return "";
  }
  if (PLAIN_FORBIDDEN.test(text) || (PLAIN_LEADING.test(text) && !/^-?\d/.test(text))) {
    errors.push(`${where}: put this value in double quotes (it contains ": ", " #" or starts with a YAML symbol)`);
  }
  return text;
}

function inlineList(raw, where, errors) {
  const inner = raw.trim().slice(1, -1).trim();
  if (!inner) return [];
  const items = [];
  // Split on commas outside double quotes.
  let current = "";
  let quoted = false;
  for (const char of inner) {
    if (char === '"' && !current.endsWith("\\")) quoted = !quoted;
    if (char === "," && !quoted) {
      items.push(current);
      current = "";
    } else {
      current += char;
    }
  }
  items.push(current);
  return items.map((item) => scalar(item, where, errors)).filter((item) => item !== "");
}

// `text` -> `{ data, body, bodyLine }`; problems are pushed onto `errors` as `<file>: ...`.
export function parseFrontMatter(text, file, errors = []) {
  const lines = String(text).replace(/\r\n/g, "\n").split("\n");
  if (lines[0] !== "---") {
    errors.push(`${file}: must start with a "---" front-matter block`);
    return { data: {}, missing: true, body: String(text), bodyLine: 1 };
  }
  const end = lines.indexOf("---", 1);
  if (end < 0) {
    errors.push(`${file}: front matter has no closing "---"`);
    return { data: {}, missing: true, body: "", bodyLine: lines.length };
  }
  const data = {};
  let listKey = null;
  for (let index = 1; index < end; index += 1) {
    const line = lines[index];
    const where = `${file}:${index + 1}`;
    if (!line.trim() || line.trim().startsWith("#")) continue;
    const item = /^\s+-\s+(.*)$/.exec(line);
    if (item) {
      if (!listKey) errors.push(`${where}: a "- item" line must follow a list field such as "keywords:"`);
      else data[listKey].push(scalar(item[1], where, errors));
      continue;
    }
    const field = /^([A-Za-z][A-Za-z0-9_-]*):(?:\s+(.*))?$/.exec(line);
    if (!field) {
      errors.push(`${where}: expected "field: value"`);
      listKey = null;
      continue;
    }
    const [, key, raw = ""] = field;
    listKey = null;
    if (Object.hasOwn(data, key)) errors.push(`${where}: "${key}" is set twice`);
    if (!KNOWN.has(key)) {
      // Report the field once; its value (and any "- item" lines under it) is not read.
      errors.push(`${where}: unknown front-matter field "${key}"`);
      while (index + 1 < end && /^\s+-\s/.test(lines[index + 1])) index += 1;
      continue;
    }
    if (LISTS.has(key)) {
      if (!raw.trim()) {
        data[key] = [];
        listKey = key;
      } else if (raw.trim().startsWith("[") && raw.trim().endsWith("]")) {
        data[key] = inlineList(raw, where, errors);
      } else {
        errors.push(`${where}: "${key}" is a list — write [a, b] or one "- item" per line`);
        data[key] = [];
      }
    } else {
      data[key] = scalar(raw, where, errors);
    }
  }
  return { data, body: lines.slice(end + 1).join("\n"), bodyLine: end + 2 };
}

// Headings and links of a topic body, skipping fenced code and inline code.
export function scanTopicBody(body) {
  const headings = [];
  const links = [];
  let fenced = false;
  String(body).split("\n").forEach((line, index) => {
    if (FENCE.test(line.trim())) {
      fenced = !fenced;
      return;
    }
    if (fenced) return;
    const heading = HEADING.exec(line);
    if (heading) headings.push({ level: heading[1].length, text: heading[2].trim(), anchor: headingAnchor(heading[2]), line: index });
    for (const match of line.replace(/`[^`]*`/g, "").matchAll(LINK)) {
      links.push({ href: match[2], line: index });
    }
  });
  return { headings, links };
}

// One topic file -> the topic record the app ships, plus the file's own errors. `path` is
// relative to docs/help/ with forward slashes.
// `options.label` names the file in messages and `options.lineOffset` is subtracted from body line
// numbers: both are for guides that live outside docs/help/ and get their front matter from the
// sidecar (SW-7494), so an error points at the real file and line.
export function parseHelpTopic(text, path, options = {}) {
  const errors = [];
  const file = options.label ?? `docs/help/${path}`;
  const lineOffset = options.lineOffset ?? 0;
  const { data, body, bodyLine, missing } = parseFrontMatter(text, file, errors);
  for (const key of missing ? [] : REQUIRED) {
    if (!Object.hasOwn(data, key)) errors.push(`${file}: missing required front-matter field "${key}"`);
  }
  if (data.id !== undefined && !isTopicId(data.id)) errors.push(`${file}: id "${data.id}" must be kebab-case (a-z, 0-9, single hyphens)`);
  if (data.title !== undefined && !String(data.title).trim()) errors.push(`${file}: title is empty`);
  if (data.kind !== undefined && !HELP_KINDS.includes(data.kind)) errors.push(`${file}: kind "${data.kind}" must be one of ${HELP_KINDS.join(", ")}`);
  if (data.summary !== undefined && !String(data.summary).trim()) errors.push(`${file}: summary is empty`);
  if (Array.isArray(data.keywords) && !data.keywords.length) errors.push(`${file}: keywords needs at least one entry`);
  let order = DEFAULT_ORDER;
  if (data.order !== undefined) {
    order = Number(data.order);
    if (!Number.isInteger(order)) errors.push(`${file}: order must be an integer`);
  }
  const folder = path.includes("/") ? path.split("/")[0] : "";
  const group = HELP_GROUPS.find((entry) => entry.folder === folder);
  if (!group) errors.push(`${file}: put topics under one of ${HELP_GROUPS.map((entry) => `docs/help/${entry.folder}/`).join(", ")}`);

  const { headings, links } = scanTopicBody(body);
  const anchors = [];
  for (const heading of headings) {
    const where = `${file}:${bodyLine + heading.line - lineOffset}`;
    if (heading.level === 1) errors.push(`${where}: start sections at "##" — the title comes from front matter`);
    if (!heading.anchor) errors.push(`${where}: heading "${heading.text}" has no anchor text`);
    else if (anchors.includes(heading.anchor)) errors.push(`${where}: heading anchor "${heading.anchor}" is used twice in this topic`);
    else anchors.push(heading.anchor);
  }
  const appliesTo = [];
  for (const entry of data.appliesTo ?? []) {
    const parsed = parseAppliesTo(entry);
    if (!parsed) errors.push(`${file}: appliesTo "${entry}" must be <advanced|simple>:<page>[/<subView>][#<anchor>]`);
    else appliesTo.push(parsed);
  }
  const helpLinks = [];
  const appLinks = [];
  for (const link of links) {
    const where = `${file}:${bodyLine + link.line - lineOffset}`;
    if (link.href.startsWith("app:")) {
      const page = parseAppLink(link.href);
      if (!page) errors.push(`${where}: malformed app link "${link.href}" (use app:<page id>)`);
      else appLinks.push({ page, href: link.href, where });
      continue;
    }
    const isHelp = link.href.startsWith("help:") || link.href.startsWith("#");
    if (!isHelp) continue;
    const parsed = parseHelpLink(link.href);
    if (!parsed) errors.push(`${where}: malformed help link "${link.href}" (use help:<topic>#<anchor>)`);
    else helpLinks.push({ ...parsed, href: link.href, where });
  }

  const topic = {
    id: data.id ?? "",
    title: data.title ?? "",
    kind: data.kind ?? "",
    summary: data.summary ?? "",
    keywords: data.keywords ?? [],
    related: data.related ?? [],
    appliesTo: (data.appliesTo ?? []).map(String),
    group: group?.folder ?? "",
    order,
    path,
    headings: headings.map(({ level, text: headingText, anchor }) => ({ level, text: headingText, anchor })),
    anchors,
    body: body.replace(/^\n+/, ""),
  };
  return { topic, errors, appliesTo, helpLinks, appLinks, file };
}

// Every topic file -> `{ topics, contexts, errors }`. `files` is `[{ path, text }]` with paths
// relative to docs/help/ (optional `label` and `lineOffset`: see parseHelpTopic). `contexts` maps each claimed context key to `{ topic, anchor }`.
// `appPages`, when given, lists the page ids an `app:<page>` link may open (the Advanced
// `navSections` ids); the integrity test passes them, the build only checks the link syntax.
export function buildHelpCorpus(files, { appPages } = {}) {
  const parsed = [...files]
    .sort((a, b) => a.path.localeCompare(b.path))
    .map(({ path, text, label, lineOffset }) => parseHelpTopic(text, path, { label, lineOffset }));
  const errors = parsed.flatMap((entry) => entry.errors);
  const byId = new Map();
  for (const entry of parsed) {
    const { id } = entry.topic;
    if (!id) continue;
    if (byId.has(id)) errors.push(`${entry.file}: topic id "${id}" is already used by ${byId.get(id).file}`);
    else byId.set(id, entry);
  }
  const contexts = {};
  const claimedBy = {};
  for (const entry of parsed) {
    const { topic, file } = entry;
    for (const related of topic.related) {
      if (!byId.has(related)) errors.push(`${file}: related topic "${related}" does not exist`);
      else if (related === topic.id) errors.push(`${file}: a topic cannot list itself as related`);
    }
    for (const claim of entry.appliesTo) {
      if (claim.anchor && !topic.anchors.includes(claim.anchor)) {
        errors.push(`${file}: appliesTo "${claim.key}#${claim.anchor}" names an anchor this topic does not have`);
      }
      if (Object.hasOwn(claimedBy, claim.key)) {
        errors.push(`${file}: context "${claim.key}" is already claimed by ${claimedBy[claim.key]}`);
        continue;
      }
      claimedBy[claim.key] = file;
      contexts[claim.key] = { topic: topic.id, anchor: claim.anchor };
    }
    for (const link of entry.helpLinks) {
      const target = link.topic ? byId.get(link.topic)?.topic : topic;
      if (!target) errors.push(`${link.where}: help link "${link.href}" points at missing topic "${link.topic}"`);
      else if (link.anchor && !target.anchors.includes(link.anchor)) {
        errors.push(`${link.where}: help link "${link.href}" points at missing anchor "${link.anchor}" in "${target.id}"`);
      }
    }
    for (const link of appPages ? entry.appLinks : []) {
      if (!appPages.includes(link.page)) errors.push(`${link.where}: app link "${link.href}" points at unknown page "${link.page}"`);
    }
  }
  const topics = parsed.map((entry) => entry.topic);
  return { topics, contexts, errors };
}
