// SW-7491 — the shared Markdown renderer's two in-app help options: heading ids and in-app links.
// Without the options, output is unchanged (prompt guides, editor and RefMod guides).

import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Markdown } from "./Markdown.jsx";

const CONTENT = "## Model & output\n\nSee [quant tiers](help:models#quant-tier) or [docs](https://example.com).\n\n- **Bold** [in list](help:models)\n";

describe("Markdown help options (SW-7491)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  it("gives headings ids and turns claimed links into in-app links", () => {
    const opened = vi.fn();
    const link = (href) => (href.startsWith("help:") ? { href: `#${href.slice(5)}`, onClick: (event) => { event.preventDefault(); opened(href); } } : undefined);
    act(() => root.render(<Markdown content={CONTENT} headingId={(text) => `h-${text.length}`} link={link} />));
    expect(container.querySelector("h2").id).toBe("h-14");
    const [help, external, listed] = container.querySelectorAll("a");
    expect(help.getAttribute("href")).toBe("#models#quant-tier");
    expect(help.getAttribute("target")).toBeNull();
    expect(external.getAttribute("href")).toBe("https://example.com");
    expect(external.getAttribute("target")).toBe("_blank");
    expect(listed.textContent).toBe("in list");
    act(() => help.dispatchEvent(new window.MouseEvent("click", { bubbles: true, cancelable: true })));
    expect(opened).toHaveBeenCalledWith("help:models#quant-tier");
  });

  it("renders as before without the options: no ids, unknown schemes as plain text", () => {
    act(() => root.render(<Markdown content={CONTENT} />));
    expect(container.querySelector("h2").hasAttribute("id")).toBe(false);
    expect([...container.querySelectorAll("a")].map((anchor) => anchor.getAttribute("href"))).toEqual(["https://example.com"]);
    expect(container.textContent).toContain("quant tiers");
  });
});
