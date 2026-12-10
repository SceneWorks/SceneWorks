// SW-7493 — HelpLink, the InfoTip help target and sub-view reporting, against a stand-in shell.
// The real shells (App, SimpleShell) are covered in App.helpLinks.test.jsx and
// simple/SimpleShell.help.test.jsx.

import React, { act, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { dirname, resolve as resolvePath } from "node:path";
import { fileURLToPath } from "node:url";
import { InfoTip } from "../components/InfoTip.jsx";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { HelpActionsContext, useHelpActions } from "./helpActions.js";
import { helpHref, resolveHelpTarget } from "./helpContext.js";
import { HelpLink } from "./HelpLink.jsx";
import { reportedSubViews, useHelpSubView } from "./useHelpSubView.js";

const PAGE = { mode: "advanced", page: "Studio", facets: { tool: ["crop", "move"], mode: ["text", "edit"] } };

let root, container, shell, shellRenders, open;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  shellRenders = 0;
  open = vi.fn();
});
afterEach(async () => { await unmountRoot(root, container); vi.restoreAllMocks(); });

function Shell({ children }) {
  shellRenders += 1;
  shell = useHelpActions(open);
  return <HelpActionsContext.Provider value={shell}>{children}</HelpActionsContext.Provider>;
}
// What the help icon would hand Help: the reports for one mode and page.
const subViewsFor = (mode, page) => reportedSubViews({ mode, page, reports: [...shell.reports] });

let setFacets;
function Page({ declaration = PAGE, initial }) {
  const [facets, set] = useState(initial);
  setFacets = set;
  useHelpSubView(declaration, facets);
  return null;
}

const render = (node) => act(async () => root.render(node));

describe("HelpLink", () => {
  it("opens its topic section through the shell and keeps a #help address", async () => {
    await render(<Shell><HelpLink anchor="device" topic="settings">Device settings</HelpLink></Shell>);
    const link = container.querySelector("a.help-link");
    expect(link.textContent).toBe("Device settings");
    expect(link.getAttribute("href")).toBe("#help/settings/device");
    await click(link);
    expect(open).toHaveBeenCalledWith({ topic: "settings", anchor: "device" });
  });

  it("uses the same address as helpHref", async () => {
    await render(<><HelpLink topic="settings" /><HelpLink anchor="simple-ui" topic="queue" /></>);
    const [top, section] = container.querySelectorAll("a.help-link");
    expect(top.getAttribute("href")).toBe(helpHref("settings"));
    expect(section.getAttribute("href")).toBe(helpHref("queue", "simple-ui"));
  });

  it("defaults its text to the label, leaves modified clicks to the browser and is plain outside a shell", async () => {
    await render(<><Shell><HelpLink topic="queue" /></Shell><HelpLink label="Read more" topic="queue" /></>);
    const [inShell, outside] = container.querySelectorAll("a.help-link");
    expect(inShell.textContent).toBe("Learn more");
    expect(inShell.getAttribute("href")).toBe("#help/queue");
    const modified = new MouseEvent("click", { bubbles: true, cancelable: true, metaKey: true });
    await act(async () => inShell.dispatchEvent(modified));
    expect(open).not.toHaveBeenCalled();
    expect(modified.defaultPrevented).toBe(false);
    expect(outside.textContent).toBe("Read more");
    const plain = new MouseEvent("click", { bubbles: true, cancelable: true });
    await act(async () => outside.dispatchEvent(plain));
    expect(plain.defaultPrevented).toBe(false);
  });
});

describe("InfoTip help target", () => {
  const tip = () => container.querySelector(".info-tip");
  const more = () => container.querySelector(".info-tip-more");

  it("keeps the plain tip unchanged and adds Learn more only with a help target", async () => {
    await render(<Shell><InfoTip>Plain.</InfoTip><InfoTip help="settings#device" label="About memory">Memory note.</InfoTip></Shell>);
    const [plain, withHelp] = container.querySelectorAll(".info-tip");
    expect(plain.querySelector("a")).toBeNull();
    expect(plain.querySelector(".info-tip-bubble").getAttribute("aria-hidden")).toBe("true");
    // The described text is still the tip text alone, hidden from the label's name.
    const button = withHelp.querySelector(".info-tip-button");
    const text = document.getElementById(button.getAttribute("aria-describedby"));
    expect(text.textContent).toBe("Memory note.");
    expect(text.getAttribute("role")).toBe("tooltip");
    expect(text.getAttribute("aria-hidden")).toBe("true");
    // The link is in the bubble but outside the aria-hidden text, so it is focusable.
    const link = withHelp.querySelector(".info-tip-bubble a.info-tip-more");
    expect(link.textContent).toBe("Learn more");
    expect(link.getAttribute("href")).toBe("#help/settings/device");
    expect(link.closest("[aria-hidden='true']")).toBeNull();
    // Each "Learn more" is told apart by the tip it belongs to.
    expect(link.getAttribute("aria-describedby")).toBe(text.id);
    expect(withHelp.classList.contains("info-tip--help")).toBe(true);
  });

  it("opens the section from the bubble when pinned, without unpinning first", async () => {
    await render(<Shell><label><input type="checkbox" />Memory<InfoTip help="settings#device">Note.</InfoTip></label></Shell>);
    await click(tip().querySelector(".info-tip-button"));
    expect(tip().classList.contains("pinned")).toBe(true);
    // A press inside the tip is not an outside click.
    await act(async () => more().dispatchEvent(new MouseEvent("mousedown", { bubbles: true })));
    expect(tip().classList.contains("pinned")).toBe(true);
    await click(more());
    expect(open).toHaveBeenCalledWith({ topic: "settings", anchor: "device" });
    // The click never reaches the labelled checkbox.
    expect(container.querySelector("input").checked).toBe(false);
  });

  it("is reachable by keyboard: the link takes focus and activates", async () => {
    await render(<Shell><InfoTip help="queue">Note.</InfoTip></Shell>);
    expect(more().getAttribute("tabindex")).toBeNull();
    await act(async () => more().focus());
    expect(document.activeElement).toBe(more());
    // Enter on a focused link fires a click.
    await click(more());
    expect(open).toHaveBeenCalledWith({ topic: "queue", anchor: null });
  });

  it("styles the bubble to stay open under the pointer and while the link has focus", () => {
    // jsdom applies no stylesheet, so the hover and focus behaviour is checked as CSS rules.
    const rules = readFileSync(resolvePath(dirname(fileURLToPath(import.meta.url)), "../components/InfoTip.css"), "utf8").replace(/\s+/g, " ");
    expect(rules).toContain(".info-tip--help .info-tip-bubble { pointer-events: auto; }");
    expect(rules).toMatch(/\.info-tip--help \.info-tip-bubble::after \{ content: ""; position: absolute; top: 100%;/);
    expect(rules).toMatch(/\.info-tip--help \.info-tip-bubble:focus-within \{ opacity: 1; visibility: visible;/);
    expect(rules).toMatch(/\.info-tip:hover \.info-tip-bubble,/);
  });
});

describe("useHelpSubView", () => {
  const contexts = {
    "advanced:Studio": { topic: "studio", anchor: null },
    "advanced:Studio/tool=crop": { topic: "studio", anchor: "crop" },
    "advanced:Studio/mode=edit": { topic: "studio", anchor: "edit" },
  };
  const topics = { studio: { id: "studio", anchors: ["crop", "edit"] } };
  const resolve = () => resolveHelpTarget({ contexts, topics }, { mode: "advanced", page: "Studio", subView: subViewsFor("advanced", "Studio") });

  it("reports every active facet, most specific first, and resolves to the mapped section", async () => {
    await render(<Shell><Page initial={{ mode: "edit", tool: "crop" }} /></Shell>);
    expect(subViewsFor("advanced", "Studio")).toEqual(["tool=crop", "mode=edit"]);
    expect(resolve()).toEqual({ topic: "studio", anchor: "crop" });
    // An unmapped value falls back to the next facet, then to the page topic.
    await act(async () => setFacets({ mode: "edit", tool: "move" }));
    expect(resolve()).toEqual({ topic: "studio", anchor: "edit" });
    await act(async () => setFacets({ mode: "text", tool: null }));
    expect(subViewsFor("advanced", "Studio")).toEqual(["mode=text"]);
    expect(resolve()).toEqual({ topic: "studio", anchor: null });
  });

  it("reports nothing for another page or mode, and drops undeclared values", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    await render(<Shell><Page initial={{ tool: "lasso", mode: "edit", extra: "x" }} /></Shell>);
    expect(subViewsFor("advanced", "Studio")).toEqual(["mode=edit"]);
    expect(subViewsFor("simple", "Studio")).toEqual([]);
    expect(subViewsFor("advanced", "Other")).toEqual([]);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("tool=lasso, facet extra"));
  });

  it("merges facets reported by several components of one page", async () => {
    function Tool() {
      useHelpSubView(PAGE, { tool: "crop" });
      return null;
    }
    await render(<Shell><Page initial={{ mode: "edit" }} /><Tool /></Shell>);
    expect(subViewsFor("advanced", "Studio")).toEqual(["tool=crop", "mode=edit"]);
  });

  it("lets the most recent report win a same-facet conflict, with a development warning", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    function Tool({ tool }) {
      useHelpSubView(PAGE, { tool });
      return null;
    }
    await render(<Shell><Page initial={{ tool: "crop" }} /><Tool tool="move" /></Shell>);
    expect(subViewsFor("advanced", "Studio")).toEqual(["tool=move"]);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("report tool=crop and tool=move; the most recent report (move) wins"));
    // A later change on the first reporter makes it the most recent.
    await act(async () => setFacets({ tool: "crop", mode: "edit" }));
    expect(subViewsFor("advanced", "Studio")).toEqual(["tool=crop", "mode=edit"]);
  });

  it("withdraws the report on unmount, so the next page never sees a stale sub-view", async () => {
    await render(<Shell><Page initial={{ tool: "crop" }} /></Shell>);
    expect(subViewsFor("advanced", "Studio")).toEqual(["tool=crop"]);
    await render(<Shell>{null}</Shell>);
    expect(subViewsFor("advanced", "Studio")).toEqual([]);
    expect(resolve()).toEqual({ topic: "studio", anchor: null });
  });

  it("never re-renders the shell or changes its context value when the sub-view changes", async () => {
    await render(<Shell><Page initial={{ tool: "crop" }} /></Shell>);
    const actions = shell;
    const before = shellRenders;
    for (const tool of ["move", "crop", "move", null]) await act(async () => setFacets({ tool }));
    expect(shellRenders).toBe(before);
    expect(shell).toBe(actions);
  });
});
