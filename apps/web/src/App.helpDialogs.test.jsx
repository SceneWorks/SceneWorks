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
import { catalogView, PROMPT_BUILDER_CATALOG } from "./screens/promptBuilder/catalog.js";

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

afterEach(async () => {
  resetAccessTokenForTests();
  await unmountRoot(root, container);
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

// Codex review on PR #3661 (round 2): history navigation into Help moves the shell without any of
// its own buttons, so the shell's dialogs and sheets must close on that path too. Help, then its
// Back button to the studio, then a dialog or sheet, then the browser's Back (or a help address
// typed over the page) returns to Help with nothing over it.
describe("history navigation into Help clears what is open over the page", () => {
  // Back/forward: the browser fires popstate in a later task.
  async function travel(step) {
    const before = window.location.href;
    await act(async () => {
      window.history.go(step);
      for (let tick = 0; tick < 50 && window.location.href === before; tick += 1) await new Promise((resolve) => setTimeout(resolve, 1));
      await new Promise((resolve) => setTimeout(resolve, 1));
    });
    await settle();
  }
  async function typeHelpAddress() {
    await act(async () => {
      window.history.pushState(null, "", "#help/settings");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    await settle();
  }
  const helpIcon = (ui) => container.querySelector(ui === "simple" ? ".su-topbar-help" : ".topbar .topbar-help");
  const sheet = () => document.querySelector(".su-sheet");
  const helpShown = () => container.querySelector(".help-home, .help-topic-title") !== null;

  async function helpThenBackToStudio(ui) {
    await renderApp(ui);
    if (ui === "advanced") {
      await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Image"));
      await settle();
    }
    await click(helpIcon(ui));
    await settle();
    expect(helpShown()).toBe(true);
    await click(container.querySelector(".help-back"));
    await settle();
    expect(helpShown()).toBe(false);
  }
  async function openSimpleSheet() {
    const model = [...container.querySelectorAll(".su-select")].find((node) => node.textContent.includes("Z-Image"));
    await click(model);
    await settle();
    expect(sheet()).not.toBeNull();
  }

  it.each([
    ["simple", "the studio picker", "Back", openPicker, picker],
    ["simple", "a sheet", "Back", openSimpleSheet, sheet],
    ["simple", "the studio picker", "a help address", openPicker, picker],
    ["simple", "a sheet", "a help address", openSimpleSheet, sheet],
    ["advanced", "the studio picker", "Back", openPicker, picker],
    ["advanced", "the studio picker", "a help address", openPicker, picker],
  ])("in the %s UI, closes %s when %s opens Help", async (ui, _name, entry, open, shown) => {
    await helpThenBackToStudio(ui);
    await open(ui);
    if (entry === "Back") await travel(-1);
    else await typeHelpAddress();
    expect(helpShown()).toBe(true);
    expect(shown()).toBeNull();
    expect(anyDialog()).toBeNull();
    // Forward again leaves Help for the studio with nothing reopened.
    if (entry === "Back") {
      await travel(1);
      expect(helpShown()).toBe(false);
      expect(shown()).toBeNull();
    }
  });
});

// Codex review on PR #3661: Help from a studio's builder with unsent picks waits for the page-exit
// guard's discard question. Keeping the build leaves the studio, the builder and its picks as they
// were (the studio did not unmount and release the builder); discarding opens Help.
describe("in the Simple UI, Help from a studio's builder with unsent picks", () => {
  const subjectStep = PROMPT_BUILDER_CATALOG.steps[0];
  const subjectTitle = catalogView(PROMPT_BUILDER_CATALOG, "person").stepById.get(subjectStep.id).categories[0].options[0].title;
  const subjectTile = () => [...builder().querySelectorAll(".prompt-builder-tile")].find((button) => button.textContent.trim() === subjectTitle);
  const confirmDialog = () => document.querySelector(".app-confirm-modal");

  async function askForHelpWithUnsentPicks() {
    await renderApp("simple");
    await click(container.querySelector('.su-root button[data-tool="promptBuilder"]'));
    await settle();
    expect(builder()).not.toBeNull();
    await click(subjectTile());
    await settle();
    expect(subjectTile().getAttribute("aria-pressed")).toBe("true");
    await openHelpFrom(builder());
    expect(confirmDialog()).not.toBeNull();
  }

  it("keeps the studio, the builder and its picks when the user keeps building", async () => {
    await askForHelpWithUnsentPicks();
    await click(buttonByText(confirmDialog(), "Keep building"));
    await settle();
    expect(confirmDialog()).toBeNull();
    expect(helpTitle()).toBeUndefined();
    expect(window.location.hash).toBe("");
    expect(container.querySelector(".su-topbar-title strong").textContent).toBe("Image Studio");
    expect(container.querySelector("#su-image-prompt")).not.toBeNull();
    expect(builder()).not.toBeNull();
    expect(subjectTile().getAttribute("aria-pressed")).toBe("true");
  });

  it("opens Help at the builder's topic and closes the builder when the user discards", async () => {
    await askForHelpWithUnsentPicks();
    await click(buttonByText(confirmDialog(), "Discard"));
    await settle();
    expect(confirmDialog()).toBeNull();
    expect(helpTitle()).toBe("Prompt Builder");
    expect(builder()).toBeNull();
    expect(anyDialog()).toBeNull();
  });
});
