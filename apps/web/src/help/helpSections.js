import { headingAnchor } from "./helpSlug.js";

// A help topic as search sections (SW-7492, E8): its introduction (the text before the first
// heading, which also carries the topic's summary and keywords) and one section per heading.
// No search engine here: the build (vite-plugin-editor-guides.js) splits every topic body with
// `splitSections` into the lazy search corpus, and the browser completes each part with the
// topic's front matter (`sectionRecords`), so the index sees exactly what `topicSections` gives.

const HEADING = /^(#{1,6})\s+(.*)$/;
const FENCE = /^```/;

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

// A topic body -> its parts as `[anchor, heading, text]`: the introduction first (anchor and
// heading null), then one per heading. A heading inside fenced code is text.
export function splitSections(body) {
  const parts = [];
  let current = { anchor: null, heading: null, lines: [] };
  let fenced = false;
  const close = () => parts.push([current.anchor, current.heading, plainText(current.lines.join("\n"))]);
  for (const line of String(body).split("\n")) {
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
  return parts;
}

// A topic's front matter and its `splitSections` parts -> its sections: `{ id, topic, label,
// anchor, heading, title, topicTitle, summary, keywords, text }`. `label` is the topic title shown
// in results; `title`, `summary` and `keywords` are searched on the introduction only,
// `topicTitle` on every other section.
export function sectionRecords(topic, parts) {
  return parts.map(([anchor, heading, text]) => {
    const intro = anchor === null;
    return {
      id: `${topic.id}#${anchor ?? ""}`,
      topic: topic.id,
      label: topic.title,
      anchor,
      heading,
      title: intro ? topic.title : "",
      topicTitle: intro ? "" : topic.title,
      summary: intro ? topic.summary : "",
      keywords: intro ? topic.keywords.join(" ") : "",
      text,
    };
  });
}

// A whole topic (front matter and body) -> its sections.
export function topicSections(topic) {
  return sectionRecords(topic, splitSections(topic.body));
}
