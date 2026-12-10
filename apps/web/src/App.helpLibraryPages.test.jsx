// SW-7503 — the top-bar help icon follows the sub-view each Library page reports: the Assets
// collection and batch selection, the Pose Library and Key Point Library tabs, the Presets list
// and editor, and the Models tabs and the open Add a model panel. Written in the style of the
// Settings case in App.helpLinks.test.jsx.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";

const ASSET = { id: "asset-1", projectId: "project", type: "image", displayName: "Harbour at dusk", tags: [], status: {} };

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  window.innerWidth = 1440;
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project", name: "Project" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi: false });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/projects/project/assets")) return response([ASSET]);
    return response([]);
  }));
});
afterEach(async () => { await unmountRoot(root, container); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const navItem = (label) => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label);
const topbarTitle = () => container.querySelector(".topbar-title h1").textContent;
const helpIcon = () => container.querySelector(".topbar .topbar-help");
const button = (text, scope = container) =>
  [...scope.querySelectorAll("button")].find((element) => element.textContent.trim() === text);
// The help link an empty state shows, found by its target.
const helpLink = (href) => container.querySelector(`a.help-link[href="${href}"]`);
const tab = (text) =>
  [...container.querySelectorAll("[role=tab]")].find((element) => element.textContent.trim().startsWith(text));

async function renderApp() {
  await act(async () => root.render(<App />));
  await settle();
}

// Opens help from the icon, checks the topic and section, and returns to the page.
async function expectHelpAt(topic, anchor, page) {
  await click(helpIcon());
  expect(container.querySelector(".help-topic-title").textContent, anchor).toBe(topic);
  expect(document.activeElement, anchor).toBe(container.querySelector(`#help-${anchor}`));
  await click(container.querySelector(".help-back"));
  await settle();
  expect(topbarTitle()).toBe(page);
}

it("opens the Assets section for the collection and the batch bar", async () => {
  await renderApp();
  await click(navItem("Assets"));
  await settle();
  await expectHelpAt("Assets", "assets-and-trashcan", "Assets");
  await click(button("Trashcan"));
  expect(helpLink("#help/assets/import-search-and-filters"), "empty grid").not.toBeNull();
  await expectHelpAt("Assets", "trashcan", "Assets");
  await click(button("Assets", container.querySelector("[aria-label='Asset collection']")));
  const check = container.querySelector("input[aria-label='Select Harbour at dusk']");
  expect(check).not.toBeNull();
  await click(check);
  await expectHelpAt("Assets", "batch-actions", "Assets");
});

// SW-7505: the Batch operations dialog's own help button opens its section.
it("opens the Batch operations section from the Batch dialog's help button", async () => {
  await renderApp();
  await click(navItem("Assets"));
  await settle();
  await click(container.querySelector("input[aria-label='Select Harbour at dusk']"));
  await click(button("Batch…"));
  await settle();
  const dialogHelp = document.body.querySelector('[role="dialog"] button[aria-label="Help for this dialog"]');
  expect(dialogHelp).not.toBeNull();
  await click(dialogHelp);
  expect(container.querySelector(".help-topic-title").textContent).toBe("Assets");
  expect(document.activeElement).toBe(container.querySelector("#help-batch-operations"));
});

it("opens the Pose Library and Key Point Library tab sections", async () => {
  await renderApp();
  await click(navItem("Pose Library"));
  await settle();
  expect(helpLink("#help/pose-library/create"), "no saved poses").not.toBeNull();
  await expectHelpAt("Pose Library", "poses", "Pose Library");
  await click(button("Trashcan"));
  await expectHelpAt("Pose Library", "trashcan", "Pose Library");
  await click(tab("Create"));
  await expectHelpAt("Pose Library", "create", "Pose Library");

  await click(navItem("Key Point Library"));
  await settle();
  expect(helpLink("#help/key-point-library/capture"), "no captured presets").not.toBeNull();
  for (const [label, anchor] of [["Capture", "capture"], ["Collections", "collections"], ["Library", "library"]]) {
    await click(tab(label));
    await expectHelpAt("Key Point Library", anchor, "Key Point Library");
  }
});

it("opens the Presets list or editor section", async () => {
  await renderApp();
  await click(navItem("Presets"));
  await settle();
  expect(helpLink("#help/presets"), "no presets yet").not.toBeNull();
  await expectHelpAt("Presets", "preset-list", "Presets");
  await click(button("New preset"));
  await expectHelpAt("Presets", "editor", "Presets");
});

it("opens the Models tab section, and the Add a model choice while the panel is open", async () => {
  await renderApp();
  await click(navItem("Models"));
  await settle();
  for (const [label, anchor] of [["Video Models", "video-models"], ["LoRAs", "loras"], ["RefMods", "refmods"], ["Image Models", "image-models"]]) {
    await click(tab(label));
    if (anchor === "loras") expect(helpLink("#help/models/import-lora"), "no user LoRAs").not.toBeNull();
    if (anchor === "refmods") expect(helpLink("#help/models/import-refmods"), "no RefMods").not.toBeNull();
    await expectHelpAt("Models", anchor, "Models");
  }
  await click(container.querySelector(".checkpoint-import-toggle"));
  expect(helpLink("#help/models/use-existing-model-library"), "no linked libraries").not.toBeNull();
  await expectHelpAt("Models", "use-existing-model-library", "Models");
  // Help unmounted the page, so the panel is closed again: the tab section opens.
  await expectHelpAt("Models", "image-models", "Models");
  await click(container.querySelector(".checkpoint-import-toggle"));
  const ownership = [...container.querySelectorAll("[aria-label='Model ownership'] [role=radio]")];
  await click(ownership.find((choice) => choice.textContent.startsWith("Add to SceneWorks")));
  await expectHelpAt("Models", "add-to-sceneworks", "Models");
});
