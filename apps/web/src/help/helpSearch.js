import MiniSearch from "minisearch";
import { headingAnchor } from "./helpSlug.js";

// Help search (SW-7492, E8; MiniSearch per decision D4). Offline: the index is built in the
// browser from the bundled topics the first time someone searches, inside the lazy Help chunk.
//
// Every topic is split into sections: its introduction (the text before the first heading,
// which also carries the topic's summary and keywords) and one section per heading. A result
// is one section, so choosing it opens the topic at that heading.

const HEADING = /^(#{1,6})\s+(.*)$/;
const FENCE = /^```/;
const LIMIT = 12;
const BEFORE = 50;
const AFTER = 110;

const SEARCH = {
  // A topic's own title ranks its introduction first; its sections carry the title weakly,
  // so "queue clear" still finds the Queue's section about clearing.
  boost: { title: 5, heading: 4, keywords: 3, summary: 2, topicTitle: 1.5, text: 1 },
  // The last word is still being typed, so it matches as a prefix.
  prefix: (term, index, terms) => index === terms.length - 1,
  // One wrong, missing or extra letter in any word of three letters or more.
  fuzzy: (term) => (term.length >= 3 ? 1 : 0),
};

// Markdown -> the text a reader sees: no markup, links reduced to their text.
export function plainText(markdown) {
  return String(markdown)
    .split("\n")
    .filter((line) => !FENCE.test(line.trim()) && !/^\s*\|?\s*:?-{3,}/.test(line))
    .map((line) => line
      .replace(/^\s*(?:#{1,6}|>|[-*+]|\d+\.)\s+/, "")
      .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
      .replace(/\*\*|[*`|]/g, " "))
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
}

// A topic -> its sections: `{ id, topic, label, anchor, heading, title, topicTitle, summary,
// keywords, text }`. `label` is the topic title shown in results; `title`, `summary` and
// `keywords` are searched on the introduction only, `topicTitle` on every other section.
export function topicSections(topic) {
  const sections = [];
  let current = { anchor: null, heading: null, lines: [] };
  let fenced = false;
  const close = () => {
    const intro = current.anchor === null;
    sections.push({
      id: `${topic.id}#${current.anchor ?? ""}`,
      topic: topic.id,
      label: topic.title,
      anchor: current.anchor,
      heading: current.heading,
      title: intro ? topic.title : "",
      topicTitle: intro ? "" : topic.title,
      summary: intro ? topic.summary : "",
      keywords: intro ? topic.keywords.join(" ") : "",
      text: plainText(current.lines.join("\n")),
    });
  };
  for (const line of String(topic.body).split("\n")) {
    if (FENCE.test(line.trim())) fenced = !fenced;
    const heading = !fenced && HEADING.exec(line);
    if (heading) {
      close();
      current = { anchor: headingAnchor(heading[2]), heading: plainText(heading[2]), lines: [] };
    } else {
      current.lines.push(line);
    }
  }
  close();
  return sections;
}

const indexes = new WeakMap();

// The search index for `topics` (built once per topic list).
export function helpSearchIndex(topics) {
  let entry = indexes.get(topics);
  if (!entry) {
    const sections = topics.flatMap(topicSections);
    const index = new MiniSearch({
      fields: ["title", "heading", "keywords", "summary", "topicTitle", "text"],
      storeFields: [],
      searchOptions: SEARCH,
    });
    index.addAll(sections);
    entry = { index, sections: new Map(sections.map((section) => [section.id, section])) };
    indexes.set(topics, entry);
  }
  return entry;
}

// Where `term` first occurs in `lower` as a whole word, or -1.
function wordAt(lower, term) {
  const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const found = lower.search(new RegExp(`(?:^|[^\\p{L}\\p{N}])${escaped}(?![\\p{L}\\p{N}])`, "u"));
  if (found < 0) return -1;
  return found + (lower.startsWith(term, found) ? 0 : 1);
}

// The text around a matched word, as `{ before, match, after }` (match may be ""). `terms` are
// the section's own words that matched the query; the longest one found is shown, so a short
// word such as "to" does not win over the word the user was looking for.
export function snippet(text, terms) {
  const lower = text.toLowerCase();
  let at = -1;
  let length = 0;
  for (const term of [...terms].sort((a, b) => b.length - a.length)) {
    const found = wordAt(lower, term);
    if (found >= 0) {
      at = found;
      length = term.length;
      break;
    }
  }
  if (at < 0) {
    const head = text.length > BEFORE + AFTER ? `${text.slice(0, BEFORE + AFTER).replace(/\s+\S*$/, "")}…` : text;
    return { before: head, match: "", after: "" };
  }
  let from = Math.max(0, at - BEFORE);
  let to = Math.min(text.length, at + length + AFTER);
  if (from > 0) from = text.indexOf(" ", from) + 1 || from;
  if (to < text.length) to = text.lastIndexOf(" ", to) > at + length ? text.lastIndexOf(" ", to) : to;
  return {
    before: `${from > 0 ? "…" : ""}${text.slice(from, at)}`,
    match: text.slice(at, at + length),
    after: `${text.slice(at + length, to)}${to < text.length ? "…" : ""}`,
  };
}

// `query` -> up to 12 ranked results: `{ id, topic, title, anchor, heading, snippet }`. Every
// word must match somewhere in a section; when no section has them all, any word may match.
export function searchHelp(topics, query) {
  const text = String(query ?? "").trim();
  if (!text) return [];
  const { index, sections } = helpSearchIndex(topics);
  let hits = index.search(text, { combineWith: "AND" });
  if (!hits.length) hits = index.search(text, { combineWith: "OR" });
  return hits.slice(0, LIMIT).map((hit) => {
    const section = sections.get(hit.id);
    // The section text when the match is in it; else the summary (the introduction carries
    // it) when the match is there; else the start of whichever text there is.
    let shown = snippet(section.text, hit.terms);
    if (!shown.match && section.summary) {
      const summary = snippet(section.summary, hit.terms);
      if (summary.match || !section.text) shown = summary;
    }
    return {
      id: section.id,
      topic: section.topic,
      title: section.label,
      anchor: section.anchor,
      heading: section.heading,
      snippet: shown,
    };
  });
}
