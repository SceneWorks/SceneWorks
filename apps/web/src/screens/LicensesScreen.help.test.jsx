// SW-7504 — the Licenses page's empty and error states link to their help sections.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";

const corpus = vi.hoisted(() => ({ components: [] }));
vi.mock("../data/bundledLicenses.js", () => ({
  get bundledLicenses() {
    return corpus.components;
  },
  licensesIntro: "",
}));

const { LicensesScreen } = await import("./LicensesScreen.jsx");

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); vi.unstubAllGlobals(); });

const render = async () => {
  await act(async () => root.render(<LicensesScreen />));
  await act(async () => {});
};
const helpHrefs = () => [...container.querySelectorAll("a.help-link")].map((link) => link.getAttribute("href"));
const component = (documents) => ({ id: "c", name: "Component", license: "MIT", documents });

it("links the empty list to Bundled components", async () => {
  corpus.components = [];
  await render();
  expect(container.textContent).toContain("No bundled third-party components are recorded.");
  expect(helpHrefs()).toEqual(["#help/licenses/bundled-components"]);
});

it("links a component with no license text to License documents", async () => {
  corpus.components = [component([])];
  await render();
  expect(container.textContent).toContain("No license text on file for this component.");
  expect(helpHrefs()).toEqual(["#help/licenses/license-documents"]);
});

it("links a license text that failed to load to License documents", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 500, text: async () => "" })));
  corpus.components = [component([{ key: "license", label: "License", url: "/licenses/unreachable.txt" }])];
  await render();
  expect(container.textContent).toContain("Could not load this bundled license text");
  expect(helpHrefs()).toEqual(["#help/licenses/license-documents"]);
});
