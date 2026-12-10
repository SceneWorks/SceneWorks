// Context keys, help links and context resolution for in-app help (SW-7491).
//
// A context names where the user is: UI mode + page id + optional sub-view id. Topics claim
// contexts in their own front matter (`appliesTo`), so no central registry file exists; the
// build collects the claims into one `contexts` index (vite-plugin-editor-guides.js).
//
//   context key   <mode>:<page>[/<subView>]
//   appliesTo     <context key>[#<anchor>]
//
//   mode     `advanced` or `simple`
//   page     an Advanced `navSections` id (`Image`, `LibraryDataSets`, `Help`), a Simple
//            `SIMPLE_SCREENS` id (`image`, `models`), or a gate page (HELP_GATE_PAGES)
//   subView  `<facet>=<value>` by convention, e.g. `mode=edit_image`, `tab=loras`
//   anchor   a heading anchor inside the claiming topic (helpSlug.js)
//
// Pure functions only: nothing here imports topic content, so the shell can use it without
// pulling help into the initial bundle.

export const HELP_MODES = Object.freeze(["advanced", "simple"]);

export { HELP_GATE_PAGES } from "./helpPages.js";

const PAGE = "[A-Za-z][A-Za-z0-9_-]*";
const SUB_VIEW = "[A-Za-z0-9_.=-]+";
const ANCHOR = "[\\p{L}\\p{N}_-]+";
const APPLIES_TO = new RegExp(`^(advanced|simple):(${PAGE})(?:/(${SUB_VIEW}))?(?:#(${ANCHOR}))?$`, "u");
const TOPIC_ID = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const HELP_LINK = new RegExp(`^help:([a-z0-9-]*)(?:#(${ANCHOR}))?$`, "u");
const APP_LINK = new RegExp(`^app:(${PAGE})$`);

export function isTopicId(value) {
  return TOPIC_ID.test(String(value));
}

// `{ mode, page, subView }` -> `advanced:Image/mode=edit_image`.
export function helpContextKey({ mode, page, subView } = {}) {
  return `${mode}:${page}${subView ? `/${subView}` : ""}`;
}

// One `appliesTo` entry -> `{ key, mode, page, subView, anchor }`, or null when malformed.
export function parseAppliesTo(entry) {
  const match = APPLIES_TO.exec(String(entry).trim());
  if (!match) return null;
  const [, mode, page, subView = null, anchor = null] = match;
  return { key: helpContextKey({ mode, page, subView }), mode, page, subView, anchor };
}

// A `help:<topic>#<anchor>` link -> `{ topic, anchor }`, or null when it is not a help link.
// `help:#anchor` (and a bare `#anchor` inside a topic) mean the current topic: `topic` is "".
export function parseHelpLink(href) {
  const text = String(href ?? "").trim();
  if (text.startsWith("#")) return { topic: "", anchor: text.slice(1) || null };
  const match = HELP_LINK.exec(text);
  if (!match) return null;
  return { topic: match[1], anchor: match[2] ?? null };
}

// An `app:<page>` link (SW-7492, E9) -> the Advanced `navSections` page id it opens, or null
// when it is not one. Whether the page exists is checked by buildHelpCorpus's `appPages`.
export function parseAppLink(href) {
  return APP_LINK.exec(String(href ?? "").trim())?.[1] ?? null;
}

// Help's browser address (E11, SW-7492): `#help`, `#help/<topic>` or `#help/<topic>/<anchor>`
// (read back by help/helpAddress.js). Links render with this href, so copying one gives an
// address that opens the same topic and section.
export function helpHref(topic, anchor) {
  return `#help${topic ? `/${topic}${anchor ? `/${anchor}` : ""}` : ""}`;
}

// Resolve a context to `{ topic, anchor }` with the fallback sub-view -> page -> Help home.
// `subView` may be one id or a list, most specific first. `contexts` is the build's index
// (`{ [key]: { topic, anchor } }`) and `topics` maps id -> topic (with its `anchors`). The
// result never names a missing topic or anchor: Help home is `{ topic: null, anchor: null }`.
export function resolveHelpTarget({ contexts, topics }, context = {}) {
  const home = { topic: null, anchor: null };
  if (!context?.mode || !context?.page) return home;
  const subViews = [context.subView].flat().filter(Boolean);
  const keys = [
    ...subViews.map((subView) => helpContextKey({ ...context, subView })),
    helpContextKey({ mode: context.mode, page: context.page }),
  ];
  for (const key of keys) {
    const claim = contexts?.[key];
    const topic = claim && topicById(topics, claim.topic);
    if (!topic) continue;
    const anchor = claim.anchor && topic.anchors?.includes(claim.anchor) ? claim.anchor : null;
    return { topic: topic.id, anchor };
  }
  return home;
}

function topicById(topics, id) {
  if (!topics || !id) return null;
  if (topics instanceof Map) return topics.get(id) ?? null;
  if (Array.isArray(topics)) return topics.find((topic) => topic.id === id) ?? null;
  return Object.hasOwn(topics, id) ? topics[id] : null;
}
