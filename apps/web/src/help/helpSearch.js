import MiniSearch from "minisearch";
import { topicSections } from "./helpSections.js";

export { plainText, topicSections } from "./helpSections.js";

// Help search (SW-7492, E8; MiniSearch per decision D4). Offline: the index is built in the
// browser the first time someone uses the search box, from the search corpus the build splits
// out of the topics (helpSections.js; loaded by helpContent.js, in its own lazy chunks).
//
// A result is one section of a topic (its introduction or one heading), so choosing it opens
// the topic at that heading.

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

const indexes = new WeakMap();
const topicLists = new WeakMap();

// The search index for `sections` (built once per section list).
export function helpSearchIndex(sections) {
  let entry = indexes.get(sections);
  if (!entry) {
    const index = new MiniSearch({
      fields: ["title", "heading", "keywords", "summary", "topicTitle", "text"],
      storeFields: [],
      searchOptions: SEARCH,
    });
    index.addAll(sections);
    entry = { index, sections: new Map(sections.map((section) => [section.id, section])) };
    indexes.set(sections, entry);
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

// `query` -> up to 12 ranked results over `sections` (helpSections.js): `{ id, topic, title,
// anchor, heading, snippet }`. Every word must match somewhere in a section; when no section
// has them all, any word may match.
export function searchSections(sectionList, query) {
  const text = String(query ?? "").trim();
  if (!text) return [];
  const { index, sections } = helpSearchIndex(sectionList);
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

// The same search over whole topics (front matter and body), as the integrity test has them.
export function searchHelp(topics, query) {
  let sections = topicLists.get(topics);
  if (!sections) {
    sections = topics.flatMap(topicSections);
    topicLists.set(topics, sections);
  }
  return searchSections(sections, query);
}
