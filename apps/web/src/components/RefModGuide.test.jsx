// SW-6062 — the RefMod user guide (docs/refmods.md) ships as in-app help: every section the studios
// link to exists in the guide, every in-guide link resolves, and the dialog opens at a section and
// follows in-guide links without leaving the app.

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { click, mountRoot, settle, unmountRoot } from "../testUtils/dom.js";
import { RefModGuideLink, guideSections, guideSlug } from "./RefModGuide.jsx";

const HERE = dirname(fileURLToPath(import.meta.url));
const GUIDE = readFileSync(resolve(HERE, "../../../../docs/refmods.md"), "utf8");
const SOURCES = ["../screens/training/RefModPanel.jsx", "../screens/training/RefModSources.jsx", "./RefModLibrary.jsx", "./RefModCompositionPanel.jsx", "./RefModPicker.jsx", "../screens/imageStudio/ImageRefModSettings.jsx"].map((path) =>
  readFileSync(resolve(HERE, path), "utf8"),
);

describe("RefMod guide sections (SW-6062)", () => {
  const sections = guideSections(GUIDE);
  const anchors = new Set(sections.flatMap((section) => section.anchors));

  it("slugs headings the way GitHub anchors them", () => {
    expect(guideSlug("Choosing a method: extraction tradeoffs")).toBe("choosing-a-method-extraction-tradeoffs");
    expect(guideSlug("A/B axes")).toBe("ab-axes");
    expect(guideSlug("Tokens, capacity and refusals")).toBe("tokens-capacity-and-refusals");
  });

  it("resolves every section a studio links to", () => {
    const linked = SOURCES.flatMap((source) => [...source.matchAll(/(?:section|guide)="([^"]+)"/gi)].map((match) => match[1]));
    expect(linked.length).toBeGreaterThan(10);
    for (const section of linked) expect(anchors.has(section), section).toBe(true);
  });

  it("resolves every in-guide link", () => {
    const links = [...GUIDE.matchAll(/\]\(#([^)]+)\)/g)].map((match) => match[1]);
    expect(links.length).toBeGreaterThan(0);
    for (const link of links) expect(anchors.has(link), link).toBe(true);
  });
});

describe("RefMod guide dialog (SW-6062)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
  });

  it("opens at the linked section and follows in-guide links", async () => {
    await act(async () => root.render(<RefModGuideLink section="ab-axes" />));
    await click(container.querySelector("button.refmod-guide-link"));
    const dialog = () => document.querySelector(".editor-guides-modal");
    // The guide is loaded on first open (a dynamic import).
    for (let attempt = 0; attempt < 50 && !dialog()?.querySelector("nav button"); attempt += 1) {
      await settle({ delayMs: 20 });
    }
    expect(dialog()).toBeTruthy();
    const pressed = () => dialog().querySelector('nav button[aria-pressed="true"]').textContent;
    expect(pressed()).toBe("Using RefMods in Video Studio");
    expect(dialog().textContent).toContain("A/B axes");
    // An in-guide link switches the section inside the dialog.
    const link = [...dialog().querySelectorAll("a")].find((a) => a.getAttribute("href") === "#which-models-accept-refmods");
    expect(link).toBeTruthy();
    await click(link);
    expect(pressed()).toBe("RefMods and LoRAs");
    // Another document opens on GitHub.
    await click([...dialog().querySelectorAll("nav button")].find((b) => b.textContent === "API and MCP"));
    const mcp = [...dialog().querySelectorAll("a")].find((a) => a.textContent.includes("MCP server guide"));
    expect(mcp.getAttribute("href")).toBe("https://github.com/SceneWorks/SceneWorks/blob/main/docs/mcp-server.md#refmods");
  });
});
