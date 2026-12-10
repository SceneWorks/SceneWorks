// SW-7494 — how a repository guide's Markdown becomes a help topic body.
import { describe, expect, it } from "vitest";
import { externalGuideBody } from "./externalGuides.js";

const ids = { "film-editor.md": "film-editor-guide" };
const body = (text) => externalGuideBody(text, ids);

describe("externalGuideBody", () => {
  it("blanks the H1 and keeps line numbers", () => {
    expect(body("# Title\n\n## Section").split("\n")).toEqual(["", "", "## Section"]);
  });

  it("maps links to guide topics, with and without ./ and an anchor", () => {
    expect(body("[a](film-editor.md) [b](./film-editor.md#limits)")).toBe("[a](help:film-editor-guide) [b](help:film-editor-guide#limits)");
  });

  it("sends other docs to GitHub", () => {
    expect(body("[h](film-harness.md#x)")).toBe("[h](https://github.com/SceneWorks/SceneWorks/blob/main/docs/film-harness.md#x)");
  });

  it("leaves absolute and parent-relative links alone", () => {
    const text = "[a](https://example.com/film-editor.md) [b](../README.md)";
    expect(body(text)).toBe(text);
  });

  it("leaves inline code spans and both kinds of fenced code alone", () => {
    const text = "Use `[a](film-editor.md)` here\n```\n[b](film-editor.md)\n```\n~~~\n[c](film-editor.md)\n~~~\n[d](film-editor.md)";
    expect(body(text).split("\n")).toEqual([
      "Use `[a](film-editor.md)` here",
      "```",
      "[b](film-editor.md)",
      "```",
      "~~~",
      "[c](film-editor.md)",
      "~~~",
      "[d](help:film-editor-guide)",
    ]);
  });
});
