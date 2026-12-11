// SW-7503 — the Simple Model Manager reports its tab and the open Add a model choice, so the
// Simple help icon opens the matching section of the Models topic; the Simple Assets empty
// state links to the topic's Simple UI section.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { AppContext } from "../context/AppContext.js";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { SimpleShell } from "./SimpleShell.jsx";

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async () => new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } })));
  ({ root, container } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const context = { activeProject: { id: "project-1", name: "Default" }, assets: [], jobs: [], models: [], loras: [], visibleWorkers: [], theme: "light", changeTheme: () => {} };
const title = () => container.querySelector(".su-topbar-title strong").textContent;
const tab = (label) => [...container.querySelectorAll(".su-tab")].find((button) => button.textContent === label);

async function renderShell(requestedScreen) {
  await act(async () => {
    root.render(
      <AppContext.Provider value={context}>
        <SimpleShell accent="teal" lockedToSimple={false} onAccentChange={() => {}} onModeChange={() => {}} onSimpleDefaultChange={() => {}} requestedScreen={requestedScreen} simpleDefault />
      </AppContext.Provider>,
    );
  });
}

async function expectHelpAt(anchor) {
  await click(container.querySelector(".su-topbar-help"));
  expect(container.querySelector(".help-topic-title").textContent, anchor).toBe("Models");
  expect(document.activeElement, anchor).toBe(container.querySelector(`#help-${anchor}`));
  await click(container.querySelector(".help-back"));
  expect(title()).toBe("Model Manager");
}

it("opens the section for the Simple Models tab and the open Add a model choice", async () => {
  await renderShell("models");
  for (const [label, anchor] of [["LoRAs", "loras-tab"], ["Utility", "image-video-and-utility-tabs"]]) {
    await click(tab(label));
    await expectHelpAt(anchor);
  }
  await click(container.querySelector(".checkpoint-import-toggle"));
  await expectHelpAt("use-existing-model-library");
});

it("links the empty catalog and the empty Assets grid to their Simple UI sections", async () => {
  await renderShell("models");
  expect(container.querySelector(".su-empty a.help-link").getAttribute("href")).toBe("#help/models/simple-ui");
  await unmountRoot(root, container);
  ({ root, container } = mountRoot());
  await renderShell("assets");
  expect(container.querySelector(".su-empty a.help-link").getAttribute("href")).toBe("#help/assets/simple-ui");
});
