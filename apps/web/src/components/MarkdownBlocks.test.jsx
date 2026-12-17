// SW-7491 — list items, blockquotes and inline spans that shipped Markdown files use and the
// renderer used to break. Help topics hard-wrap their list items; GitHub keeps a wrapped line in
// its item (a "lazy continuation"), and the in-app Help screen has to match what GitHub shows.

import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Markdown } from "./Markdown.jsx";

const html = (content) => renderToStaticMarkup(<Markdown content={content} />);

describe("Markdown wrapped and nested list items (SW-7491)", () => {
  it("keeps an unindented wrapped line inside its list item", () => {
    const out = html(
      [
        "- Under the tiles, the **Source image** tile (Edit) or **Reference** tile (Text) picks an",
        "image. A model that cannot use a reference says so.",
        "- Next item.",
      ].join("\n"),
    );
    expect(out).toBe(
      '<div class="markdown-body"><ul><li>Under the tiles, the <strong>Source image</strong> tile (Edit) or <strong>Reference</strong> tile (Text) picks an image. A model that cannot use a reference says so.</li><li>Next item.</li></ul></div>',
    );
  });

  it("keeps indented wrapped lines in bulleted and numbered items, and bold that spans the wrap", () => {
    const out = html("1. First **bold\n   across** lines\n2. Second\ncontinues here\n\nAfter the list.");
    expect(out).toContain("<ol><li>First <strong>bold across</strong> lines</li><li>Second continues here</li></ol>");
    expect(out).toContain("<p>After the list.</p>");
  });

  it("ends the item at a blank line followed by an unindented paragraph, and at a new block", () => {
    const out = html("- one\nwrapped\n\nSeparate paragraph\n\n- two\n## Heading");
    expect(out).toBe(
      '<div class="markdown-body"><ul><li>one wrapped</li></ul><p>Separate paragraph</p><ul><li>two</li></ul><h2>Heading</h2></div>',
    );
  });

  it("nests a list under an item and continues the nested item's wrapped text", () => {
    const out = html(
      ["- Frame snap trims:", "  - **Causal** keeps the first frames.", "  - **Clip** keeps the first", "    frames left after sampling.", "- Next"].join("\n"),
    );
    expect(out).toBe(
      '<div class="markdown-body"><ul><li>Frame snap trims:<ul><li><strong>Causal</strong> keeps the first frames.</li><li><strong>Clip</strong> keeps the first frames left after sampling.</li></ul></li><li>Next</li></ul></div>',
    );
  });

  it("keeps a numbered list one list across indented paragraphs inside an item", () => {
    const out = html(
      ["1. Step one.", "", "   More about step one.", "", "2. Step two.", "", "3. Step three."].join("\n"),
    );
    expect(out).toContain("<ol><li><p>Step one.</p><p>More about step one.</p></li><li><p>Step two.</p></li><li><p>Step three.</p></li></ol>");
    expect(out.match(/<ol>/g)).toHaveLength(1);
  });

  it("renders a table indented under a list item inside that item", () => {
    const out = html(["- **Size.** Pick one:", "", "  | Aspect | Size |", "  | --- | --- |", "  | 1:1 | 4096 |", "", "  Trailing note.", "- Seed."].join("\n"));
    expect(out).toContain("<li><p><strong>Size.</strong> Pick one:</p><div class=\"markdown-table-wrap\"><table>");
    expect(out).toContain("<td>4096</td>");
    expect(out).toContain("<p>Trailing note.</p></li><li><p>Seed.</p></li>");
  });

  it("does not let a wrapped line starting with a number other than 1 start a new list", () => {
    const out = html("A paragraph that wraps right before\n2024. is not a list item.");
    expect(out).toBe('<div class="markdown-body"><p>A paragraph that wraps right before 2024. is not a list item.</p></div>');
  });
});

describe("Markdown blockquotes (SW-7491)", () => {
  it("joins wrapped quote lines, including an unmarked lazy line, into one paragraph", () => {
    const out = html("> This model is heavy: the planner runs\n> many passes\nbefore rendering.");
    expect(out).toBe('<div class="markdown-body"><blockquote><p>This model is heavy: the planner runs many passes before rendering.</p></blockquote></div>');
  });

  it("keeps paragraphs and lists inside a quote", () => {
    const out = html("> **Note.** Four things differ:\n>\n> - **One**, the front end\n>   wrapped here.\n> - **Two**.");
    expect(out).toBe(
      '<div class="markdown-body"><blockquote><p><strong>Note.</strong> Four things differ:</p><ul><li><strong>One</strong>, the front end wrapped here.</li><li><strong>Two</strong>.</li></ul></blockquote></div>',
    );
  });
});

describe("Markdown inline spans (SW-7491)", () => {
  it("leaves underscores inside words alone but still italicizes _word_", () => {
    const out = html("Files are prefix_0001, prefix_0002 and RealVisXL_V5.0_Lightning, for a _dialogue_ here.");
    expect(out).toBe(
      '<div class="markdown-body"><p>Files are prefix_0001, prefix_0002 and RealVisXL_V5.0_Lightning, for a <em>dialogue</em> here.</p></div>',
    );
  });

  it("keeps a bracketed word inside link text", () => {
    const out = html("[FLUX.1 [dev] model card](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [plain](https://example.com).");
    expect(out).toContain('<a href="https://huggingface.co/black-forest-labs/FLUX.1-dev" target="_blank" rel="noopener noreferrer">FLUX.1 [dev] model card</a>');
    expect(out).toContain('<a href="https://example.com" target="_blank" rel="noopener noreferrer">plain</a>');
  });

  it("links <https://...> autolinks", () => {
    const out = html("- Project: <https://research.nvidia.com/labs/sil/projects/pid/>");
    expect(out).toContain(
      '<a href="https://research.nvidia.com/labs/sil/projects/pid/" target="_blank" rel="noopener noreferrer">https://research.nvidia.com/labs/sil/projects/pid/</a>',
    );
  });

  it("keeps * and _ inside inline code literal", () => {
    const out = html("A `*_reflora.safetensors` bundle, and **bold** after.");
    expect(out).toContain("<code>*_reflora.safetensors</code>");
    expect(out).toContain("<strong>bold</strong>");
  });
});
