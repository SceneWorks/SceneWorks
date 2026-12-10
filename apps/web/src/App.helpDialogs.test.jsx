// SW-F404: no App-level or shell-level dialog stays over the Help page. A dialog's own "Help for
// this dialog" button opens Help at the dialog's section, and the Help-open path closes the
// dialog: the Prompt Builder's studio picker (Advanced and Simple), the builder itself and its
// Save build and Load build dialogs. (The model library dialogs are covered by
// App.helpOverlays.test.jsx and App.modelLibraryRelocate.test.jsx.)
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { writeWorkflowEmbedNoticeSeen } from "./workflowEmbed.js";

let root;
let container;

const MODELS = [
  { id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" },
  { id: "wan_t2v", name: "Wan T2V", type: "video", capabilities: ["text_to_video"], limits: { durations: [4], fps: [24], resolutions: ["1280x720"] }, recommended: true },
];

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  resetAccessTokenForTests();
  window.innerWidth = 1440;
  writeWorkflowEmbedNoticeSeen(true);
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project-1", name: "Noir" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi: false });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/models")) return response(MODELS);
    return response([]);
  }));
});

afterEach(() => {
  resetAccessTokenForTests();
  unmountRoot(root, container);
  window.history.replaceState(null, "", "/");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const picker = () => document.querySelector(".prompt-builder-target[role='dialog']");
const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const buildsDialog = () => document.querySelector(".prompt-builder-builds-dialog[role='dialog']");
const anyDialog = () => document.querySelector("[role='dialog'][aria-modal='true']");
const helpTitle = () => container.querySelector(".help-topic-title")?.textContent;
const buttonByText = (scope, text) => [...scope.querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const dialogHelpButton = (dialog) => [...dialog.querySelectorAll('button[aria-label="Help for this dialog"]')].at(-1);

async function renderApp(ui) {
  await act(async () => root.render(<App />));
  await settle();
  if (ui === "simple") {
    await click(buttonByText(container.querySelector(".sidebar-footer"), "Simple"));
    await settle();
    expect(container.querySelector(".su-root")).not.toBeNull();
  }
}

async function openPicker(ui) {
  const entries = ui === "simple" ? ".su-nav-item" : ".nav-item";
  await click([...container.querySelectorAll(entries)].find((button) => button.textContent.trim() === "Prompt Builder"));
  await settle();
  expect(picker()).not.toBeNull();
}

async function openBuilder(ui) {
  await openPicker(ui);
  await click(buttonByText(picker(), "Open Prompt Builder"));
  await settle();
  expect(builder()).not.toBeNull();
}

async function openHelpFrom(dialog) {
  await click(dialogHelpButton(dialog));
  await settle();
}

describe.each(["advanced", "simple"])("in the %s UI, Help does not open under an App-level dialog", (ui) => {
  it("closes the Prompt Builder's studio picker and opens its section", async () => {
    await renderApp(ui);
    await openPicker(ui);
    await openHelpFrom(picker());
    expect(helpTitle()).toBe("Prompt Builder");
    expect(window.location.hash).toBe("#help/prompt-builder/studio-and-model");
    expect(picker()).toBeNull();
    expect(anyDialog()).toBeNull();
  });

  it("closes the Prompt Builder", async () => {
    await renderApp(ui);
    await openBuilder(ui);
    await openHelpFrom(builder());
    expect(helpTitle()).toBe("Prompt Builder");
    expect(builder()).toBeNull();
    expect(anyDialog()).toBeNull();
  });

  it.each(["Save build", "Load build"])("closes the builder's %s dialog with the builder", async (label) => {
    await renderApp(ui);
    await openBuilder(ui);
    await click(buttonByText(builder(), label));
    await settle();
    expect(buildsDialog()).not.toBeNull();
    await openHelpFrom(buildsDialog());
    expect(helpTitle()).toBe("Prompt Builder");
    expect(window.location.hash).toBe("#help/prompt-builder/save-build-and-load-build");
    expect(buildsDialog()).toBeNull();
    expect(builder()).toBeNull();
    expect(anyDialog()).toBeNull();
  });
});
