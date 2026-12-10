import React from "react";

// Compact, dependency-free Markdown renderer for first-party prompt-guide
// content shipped from /public/prompt-guides. It covers the subset those files
// use — ATX headings, paragraphs, ordered/unordered lists (wrapped, nested and multi-block
// items), blockquotes (holding paragraphs and lists), fenced
// code blocks, GFM pipe tables, and inline bold/italic/code/links. It builds
// React elements directly (never dangerouslySetInnerHTML), so untrusted markup
// cannot inject HTML, and link hrefs are restricted to safe schemes.
//
// Tables joined the subset in sc-17161. Eight shipped guides already used pipe
// tables and every one of them rendered as literal-pipe paragraphs, separator
// row and all — the MiniMax-H3 guide opens with two of them, so its cost table
// (the thing a first-time user most needs to read before starting a two-hour
// render) was the least legible part of the page.
//
// In-app help (SW-7491) renders its topics with this same component and two options:
// `headingId(text)` gives each heading a DOM id (the help anchor rule, help/helpSlug.js), and
// `link(href)` may claim a link as in-app navigation by returning `{ href, onClick }`; such a
// link opens in place instead of a new window. Without the options nothing changes.

const HEADING = /^(#{1,6})\s+(.*)$/;
const FENCE = /^```/;
const QUOTE = /^\s*>\s?/;
// A table is a header row followed by a delimiter row — the delimiter is what makes it a table
// rather than a paragraph that happens to contain pipes, which is why both lines are required
// before either is consumed.
const TABLE_ROW = /^\s*\|.*\|\s*$/;
const TABLE_DELIMITER = /^\s*\|(?:\s*:?-{1,}:?\s*\|)+\s*$/;

// Split one pipe row into its cells: drop the leading/trailing pipe, then split on unescaped
// pipes. `\|` is the GFM escape for a literal pipe inside a cell.
function tableCells(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split(/(?<!\\)\|/)
    .map((cell) => cell.trim().replace(/\\\|/g, "|"));
}

// Per-column alignment from the delimiter row (`:--`, `--:`, `:-:`), or undefined for the default.
function tableAlignments(line) {
  return tableCells(line).map((cell) => {
    const left = cell.startsWith(":");
    const right = cell.endsWith(":");
    if (left && right) return "center";
    if (right) return "right";
    if (left) return "left";
    return undefined;
  });
}

function safeHref(url) {
  const trimmed = (url || "").trim();
  if (/^(https?:|mailto:)/i.test(trimmed)) return trimmed;
  if (/^[/#]/.test(trimmed)) return trimmed;
  return undefined;
}

const INLINE_RULES = [
  { re: /`([^`]+)`/, node: (m, key) => <code key={key}>{m[1]}</code> },
  {
    // Link text may hold one level of brackets: [FLUX.1 [dev] model card](url).
    re: /\[((?:[^[\]]|\[[^[\]]*\])+)\]\(([^)\s]+)\)/,
    node: (m, key, options) => {
      const internal = options.link?.(m[2]);
      if (internal) {
        return (
          <a key={key} href={internal.href} onClick={internal.onClick}>
            {renderInline(m[1], key, options)}
          </a>
        );
      }
      const href = safeHref(m[2]);
      if (!href) return <span key={key}>{renderInline(m[1], key, options)}</span>;
      return (
        <a key={key} href={href} target="_blank" rel="noopener noreferrer">
          {renderInline(m[1], key, options)}
        </a>
      );
    },
  },
  { re: /\*\*([^*]+)\*\*/, node: (m, key, options) => <strong key={key}>{renderInline(m[1], key, options)}</strong> },
  { re: /\*([^*]+)\*/, node: (m, key, options) => <em key={key}>{renderInline(m[1], key, options)}</em> },
  // <https://...> autolink, as in the PiD guide's reference list.
  {
    re: /<(https?:\/\/[^\s<>]+)>/,
    node: (m, key) => (
      <a key={key} href={m[1]} target="_blank" rel="noopener noreferrer">
        {m[1]}
      </a>
    ),
  },
  // Underscore emphasis needs a non-word character on both sides, so snake_case names such as
  // prefix_0001 or RealVisXL_V5.0_Lightning stay literal text.
  { re: /(?<![A-Za-z0-9])_([^_]+)_(?![A-Za-z0-9])/, node: (m, key, options) => <em key={key}>{renderInline(m[1], key, options)}</em> },
];

function renderInline(text, keyPrefix, options = {}) {
  let earliest = null;
  for (const rule of INLINE_RULES) {
    const match = rule.re.exec(text);
    if (match && (!earliest || match.index < earliest.match.index)) {
      earliest = { rule, match };
    }
  }
  if (!earliest) return text;
  const { rule, match } = earliest;
  const before = text.slice(0, match.index);
  const after = text.slice(match.index + match[0].length);
  const nodes = [];
  if (before) nodes.push(before);
  nodes.push(rule.node(match, `${keyPrefix}-${match.index}`, options));
  const rest = renderInline(after, `${keyPrefix}-r`, options);
  if (Array.isArray(rest)) nodes.push(...rest);
  else if (rest) nodes.push(rest);
  return nodes;
}

// One list marker at the start of a line: `-`, `*`, `+` or `1.`. `width` is how far the item's
// content is indented (marker plus one to four spaces); a following line indented at least that far
// belongs to the item, which is how nested lists, tables and further paragraphs attach to it.
function itemMarker(line) {
  const match = /^(\s*)([-*+]|\d+\.)( +)/.exec(line);
  if (!match) return null;
  const [, lead, marker, gap] = match;
  const spaces = gap.length > 4 ? 1 : gap.length;
  const width = lead.length + marker.length + spaces;
  return {
    ordered: /\d/.test(marker),
    number: Number.parseInt(marker, 10),
    width,
    rest: line.slice(width),
  };
}

function indentOf(line) {
  return line.length - line.trimStart().length;
}

function tableStartsAt(lines, i) {
  return TABLE_ROW.test(lines[i]) && i + 1 < lines.length && TABLE_DELIMITER.test(lines[i + 1]);
}

// A line that ends the paragraph above it. Like CommonMark, an ordered item only interrupts a
// paragraph when it starts at 1, so a wrapped line beginning "2024. ..." stays in its paragraph.
function interruptsParagraph(lines, i) {
  const line = lines[i];
  const item = itemMarker(line);
  return (
    HEADING.test(line) ||
    FENCE.test(line.trim()) ||
    QUOTE.test(line) ||
    tableStartsAt(lines, i) ||
    (item !== null && (!item.ordered || item.number === 1))
  );
}

// The list starting at lines[start]. Each item gathers its own lines — the marker line, lines
// indented to its content column, and "lazy" lines (a wrapped paragraph line that is not indented,
// which GitHub also accepts) — and is then parsed as blocks, so an item may hold several
// paragraphs, a nested list or a table. A list is loose when a blank line separates its items or
// the blocks inside one; a tight list renders item paragraphs without <p>.
function parseList(lines, start) {
  const first = itemMarker(lines[start]);
  const items = [];
  let loose = false;
  let i = start;
  while (i < lines.length) {
    const marker = itemMarker(lines[i]);
    if (!marker || marker.ordered !== first.ordered) break;
    const body = [marker.rest];
    let inFence = FENCE.test(marker.rest.trim());
    i += 1;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        let next = i + 1;
        while (next < lines.length && !lines[next].trim()) next += 1;
        if (next >= lines.length || indentOf(lines[next]) < marker.width) break;
        loose = true;
        for (; i < next; i += 1) body.push("");
        continue;
      }
      if (indentOf(line) >= marker.width) {
        const text = line.slice(marker.width);
        if (FENCE.test(text.trim())) inFence = !inFence;
        body.push(text);
        i += 1;
        continue;
      }
      if (inFence || itemMarker(line) || HEADING.test(line) || FENCE.test(line.trim()) || QUOTE.test(line) || tableStartsAt(lines, i)) break;
      body.push(line.trim()); // lazy continuation of the item's paragraph
      i += 1;
    }
    items.push(body);
    let next = i;
    while (next < lines.length && !lines[next].trim()) next += 1;
    const sibling = next < lines.length ? itemMarker(lines[next]) : null;
    if (!sibling || sibling.ordered !== first.ordered) break;
    if (next > i) loose = true;
    i = next;
  }
  return { block: { type: "list", ordered: first.ordered, loose, items: items.map(parseLines) }, next: i };
}

function parseBlocks(content) {
  return parseLines(content.replace(/\r\n/g, "\n").split("\n"));
}

function parseLines(lines) {
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      blocks.push({ type: "heading", level: heading[1].length, text: heading[2].trim() });
      i += 1;
      continue;
    }
    if (FENCE.test(line.trim())) {
      i += 1;
      const code = [];
      while (i < lines.length && !FENCE.test(lines[i].trim())) {
        code.push(lines[i]);
        i += 1;
      }
      i += 1; // skip closing fence
      blocks.push({ type: "code", text: code.join("\n") });
      continue;
    }
    if (tableStartsAt(lines, i)) {
      const header = tableCells(line);
      const align = tableAlignments(lines[i + 1]);
      i += 2;
      const rows = [];
      while (i < lines.length && TABLE_ROW.test(lines[i])) {
        rows.push(tableCells(lines[i]));
        i += 1;
      }
      blocks.push({ type: "table", header, align, rows });
      continue;
    }
    if (itemMarker(line)) {
      const list = parseList(lines, i);
      blocks.push(list.block);
      i = list.next;
      continue;
    }
    if (QUOTE.test(line)) {
      // Quote content is parsed as blocks again, so a quote may hold paragraphs (split by a bare
      // `>`) and lists; an unmarked line right after quote text is a lazy continuation.
      const quote = [];
      while (i < lines.length) {
        if (QUOTE.test(lines[i])) {
          quote.push(lines[i].replace(QUOTE, ""));
        } else if (lines[i].trim() && quote.at(-1)?.trim() && !interruptsParagraph(lines, i)) {
          quote.push(lines[i].trim());
        } else {
          break;
        }
        i += 1;
      }
      blocks.push({ type: "quote", blocks: parseLines(quote) });
      continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && (para.length === 0 || !interruptsParagraph(lines, i))) {
      para.push(lines[i].trim());
      i += 1;
    }
    blocks.push({ type: "paragraph", text: para.join(" ") });
  }
  return blocks;
}

function renderBlock(block, key, options) {
  switch (block.type) {
    case "heading": {
      const Tag = `h${Math.min(block.level, 6)}`;
      return (
        <Tag id={options.headingId?.(block.text)} key={key}>
          {renderInline(block.text, key, options)}
        </Tag>
      );
    }
    case "list": {
      const Tag = block.ordered ? "ol" : "ul";
      return (
        <Tag key={key}>
          {block.items.map((children, index) => (
            <li key={`${key}-${index}`}>
              {children.map((child, childIndex) =>
                child.type === "paragraph" && !block.loose ? (
                  <React.Fragment key={childIndex}>{renderInline(child.text, `${key}-${index}`, options)}</React.Fragment>
                ) : (
                  renderBlock(child, `${key}-${index}-${childIndex}`, options)
                ),
              )}
            </li>
          ))}
        </Tag>
      );
    }
    case "quote":
      return <blockquote key={key}>{block.blocks.map((child, index) => renderBlock(child, `${key}-${index}`, options))}</blockquote>;
    case "table":
      return (
        // Wrapped so a wide table scrolls inside its own box rather than widening the modal.
        <div className="markdown-table-wrap" key={key}>
          <table>
            <thead>
              <tr>
                {block.header.map((cell, index) => (
                  <th key={`${key}-h${index}`} style={{ textAlign: block.align[index] }}>
                    {renderInline(cell, `${key}-h${index}`, options)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {block.rows.map((row, rowIndex) => (
                <tr key={`${key}-r${rowIndex}`}>
                  {block.header.map((_, cellIndex) => (
                    <td key={`${key}-r${rowIndex}c${cellIndex}`} style={{ textAlign: block.align[cellIndex] }}>
                      {renderInline(row[cellIndex] ?? "", `${key}-r${rowIndex}c${cellIndex}`, options)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    case "code":
      return (
        <pre key={key}>
          <code>{block.text}</code>
        </pre>
      );
    case "paragraph":
    default:
      return <p key={key}>{renderInline(block.text, key, options)}</p>;
  }
}

export function Markdown({ content, headingId, link }) {
  const blocks = parseBlocks(content || "");
  const options = { headingId, link };
  return <div className="markdown-body">{blocks.map((block, index) => renderBlock(block, `b${index}`, options))}</div>;
}
