import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { changeField, errorResponse, field, FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { joinablePhrase } from "./screens/promptBuilder/buildState.js";
import { catalogView, PROMPT_BUILDER_CATALOG } from "./screens/promptBuilder/catalog.js";
import { writeWorkflowEmbedNoticeSeen } from "./workflowEmbed.js";

// SW-7473: the Prompt Builder from every studio prompt box (Advanced Video and Character Studio,
// Simple Image and Video Studio) and from the main navigation in both shells, driven through the
// real App and the real studios. Advanced Image Studio is covered by App.promptBuilder.test.jsx.
let root;
let container;

const VIDEO_LIMITS = { durations: [4, 6, 8], fps: [24, 25, 30], resolutions: ["768x512", "1280x720"] };
const MODELS = [
  { id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" },
  { id: "flux_klein", name: "FLUX Klein", type: "image", family: "flux" },
  // A structured-prompt model: the builder writes it directive lines (SW-7474).
  { id: "ideogram_4", name: "Ideogram 4", type: "image", family: "ideogram", structuredPrompt: true },
  { id: "wan_t2v", name: "Wan T2V", type: "video", capabilities: ["text_to_video", "image_to_video"], limits: VIDEO_LIMITS, recommended: true },
  { id: "ltx_2_3", name: "LTX", type: "video", capabilities: ["text_to_video", "image_to_video"], limits: VIDEO_LIMITS },
];
const CHARACTER = { id: "character", name: "Mira", type: "person", description: "", looks: [], loras: [], approvedReferences: [] };

// A promptless model: it has no prompt box, so no launch point offers the builder for it.
const PROMPTLESS = { id: "svd_xt", name: "SVD XT", type: "video", capabilities: ["image_to_video"], limits: VIDEO_LIMITS, promptless: true };

function mockFetch({ models = MODELS, characters = [CHARACTER], activeView, failModels = false } = {}) {
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project-1", name: "Noir" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi: false, ...(activeView ? { activeView } : {}) });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/models")) return failModels ? errorResponse(503, "catalog unavailable") : response(models);
    if (path.endsWith("/characters")) return response(characters);
    return response([]);
  }));
}
const fetchedPaths = () => globalThis.fetch.mock.calls.map(([url]) => new URL(String(url), "http://localhost").pathname);

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  resetAccessTokenForTests();
  window.innerWidth = 1440;
  writeWorkflowEmbedNoticeSeen(true);
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  mockFetch();
});

afterEach(() => {
  resetAccessTokenForTests();
  unmountRoot(root, container);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const builderTarget = () => builder().querySelector(".prompt-builder-heading p")?.textContent;
const picker = () => document.querySelector(".prompt-builder-target[role='dialog']");
const confirmDialog = () => document.querySelector(".app-confirm-modal");
const buttonByText = (scope, text) => [...scope.querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const builderButton = (scope = container) => scope.querySelector('button[data-tool="promptBuilder"]');
const subject = PROMPT_BUILDER_CATALOG.steps[0];
// A fresh build uses the Person variant (SW-7475), so the tile and its phrase come from that view.
const subjectOption = catalogView(PROMPT_BUILDER_CATALOG, "person").stepById.get(subject.id).categories[0].options[0];
const subjectPhrase = joinablePhrase(subjectOption.phrase);

async function typeInto(textarea, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
  await act(async () => {
    setter.call(textarea, value);
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

async function renderApp() {
  await act(async () => root.render(<App />));
  await settle();
}

async function navigate(label) {
  await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label));
  await settle({ lazy: true });
}

async function switchToSimple() {
  await click(buttonByText(container.querySelector(".sidebar-footer"), "Simple"));
  await settle({ lazy: true });
  expect(container.querySelector(".su-root")).not.toBeNull();
}

async function simpleNavigate(label) {
  await click([...container.querySelectorAll(".su-nav-item")].find((button) => button.textContent.trim() === label));
  await settle({ lazy: true });
}

async function openBuilderFrom(button) {
  expect(button).toBeTruthy();
  await click(button);
  await settle({ lazy: true });
  expect(builder()).not.toBeNull();
}

const subjectTile = () => [...builder().querySelectorAll(".prompt-builder-tile")].find((button) => button.textContent.trim() === subjectOption.title);
async function pickSubjectTile() {
  await click(subjectTile());
}

async function returnWith(action) {
  await click(buttonByText(builder(), action));
  await settle({ lazy: true });
}

async function exitDiscarding() {
  await click(buttonByText(builder(), "Exit"));
  await settle();
  await click(confirmDialog().querySelector(".danger-action"));
  await settle();
  expect(builder()).toBeNull();
}

// The E1/E3 contract every launch point must meet: the builder names this studio and its model,
// Replace and Append write this studio's prompt box and close, and Exit leaves the box alone.
// Reopening for the same studio restores the last build (SW-7477, E19), so the second open starts
// with the subject already picked.
async function expectLaunchPointWritesItsPromptBox({ promptBox, openButton, target }) {
  await typeInto(promptBox(), "A quiet harbour");
  await openBuilderFrom(openButton());
  expect(builderTarget()).toBe(`For ${target}`);
  await pickSubjectTile();
  await returnWith("Append to prompt");
  expect(builder()).toBeNull();
  expect(promptBox().value).toBe(`A quiet harbour, ${subjectPhrase}`);

  await openBuilderFrom(openButton());
  expect(subjectTile().getAttribute("aria-pressed")).toBe("true");
  await returnWith("Replace prompt");
  expect(builder()).toBeNull();
  expect(promptBox().value).toBe(subjectPhrase);

  await typeInto(promptBox(), "Kept as typed");
  await openBuilderFrom(openButton());
  // Unpick and pick again: a change since the restore, so Exit asks.
  await pickSubjectTile();
  await pickSubjectTile();
  await exitDiscarding();
  expect(promptBox().value).toBe("Kept as typed");
}

describe("Prompt Builder launch points (SW-7473)", () => {
  it("Advanced Video Studio opens the builder for Video Studio and its model and writes its prompt box", async () => {
    await renderApp();
    await navigate("Video");
    const promptBox = () => container.querySelector('.video-studio textarea[aria-label="Prompt"]');
    await expectLaunchPointWritesItsPromptBox({
      promptBox,
      openButton: () => builderButton(container.querySelector(".video-studio")),
      target: "Video Studio · Wan T2V",
    });
  });

  it("Advanced Character Studio's Test prompt opens the builder for Character Studio and the test model", async () => {
    await renderApp();
    await navigate("Characters");
    await click(container.querySelector("#character-tab-test") ?? buttonByText(container, "Test"));
    const panel = () => container.querySelector("#character-panel-test");
    await expectLaunchPointWritesItsPromptBox({
      promptBox: () => panel().querySelector("textarea"),
      openButton: () => builderButton(panel()),
      target: "Character Studio · Z-Image",
    });
  });

  it("Simple Image Studio opens the builder for Image Studio and its model and writes its prompt box", async () => {
    await renderApp();
    await switchToSimple();
    await expectLaunchPointWritesItsPromptBox({
      promptBox: () => container.querySelector("#su-image-prompt"),
      openButton: () => builderButton(),
      target: "Image Studio · Z-Image",
    });
  });

  it("Simple Video Studio opens the builder for Video Studio and its model and writes its prompt box", async () => {
    await renderApp();
    await switchToSimple();
    await simpleNavigate("Video");
    await expectLaunchPointWritesItsPromptBox({
      promptBox: () => container.querySelector("#su-video-prompt"),
      openButton: () => builderButton(),
      target: "Video Studio · Wan T2V",
    });
  });

  // SW-7474 AC1: a structured-prompt model gets the button, and the builder returns directive lines.
  it("shows the button for a structured-prompt model and returns directive lines into its prompt box", async () => {
    mockFetch({ models: [MODELS[2], MODELS[3]] });
    await renderApp();
    await switchToSimple();
    await openBuilderFrom(builderButton());
    expect(builderTarget()).toBe("For Image Studio · Ideogram 4");
    await pickSubjectTile();
    await returnWith("Replace prompt");
    expect(container.querySelector("#su-image-prompt").value).toBe(`Subject: ${subjectPhrase}`);
  });

  it("hides the Simple Video Studio button for a promptless model, as the Advanced studio does", async () => {
    mockFetch({ models: [...MODELS, PROMPTLESS] });
    localStorage.setItem("sceneworks-simple-studio", JSON.stringify({ "project-1": { video: { mode: "image_to_video", model: "svd_xt" } } }));
    await renderApp();
    await switchToSimple();
    await simpleNavigate("Video");
    // The studio is on the promptless model (its settings row names it) and offers no button.
    expect(container.querySelector(".su-root").textContent).toContain("SVD XT");
    expect(builderButton()).toBeNull();
    // The main-navigation entry leaves it out of Video Studio's models too.
    await openNavEntry([...container.querySelectorAll(".su-nav-item")].find((button) => button.textContent.trim() === "Prompt Builder"));
    await chooseStudio("Video Studio");
    expect(pickerModels()).toEqual(["Wan T2V", "LTX"]);
  });
});

describe("Prompt Builder lifetime across shells (SW-7473)", () => {
  it("keeps a Simple-shell builder while the Simple shell is on screen and drops it on a shell switch", async () => {
    await renderApp();
    await switchToSimple();
    await openBuilderFrom(builderButton());
    await pickSubjectTile();
    // Anything that re-renders the Simple shell keeps the builder: it belongs to this shell.
    await settle();
    expect(builder()).not.toBeNull();

    // A switch to Advanced (reached under the builder) asks about the build, then drops it.
    await click(buttonByText(container.querySelector(".su-nav-footer"), "Advanced"));
    await settle();
    expect(confirmDialog().textContent).toContain("Discard this prompt build?");
    await click(confirmDialog().querySelector(".danger-action"));
    await settle({ lazy: true });
    expect(container.querySelector("main.app")).not.toBeNull();
    expect(builder()).toBeNull();

    // Back in Simple, the old launch does not come back aimed at a remounted studio.
    await switchToSimple();
    expect(builder()).toBeNull();
    await typeInto(container.querySelector("#su-image-prompt"), "Fresh");
    await openBuilderFrom(builderButton());
    await pickSubjectTile();
    await returnWith("Append to prompt");
    expect(container.querySelector("#su-image-prompt").value).toBe(`Fresh, ${subjectPhrase}`);
  });

  it("drops an Advanced-shell builder when the shell switches to Simple", async () => {
    await renderApp();
    await navigate("Video");
    await openBuilderFrom(builderButton(container.querySelector(".video-studio")));
    await click(buttonByText(container.querySelector(".sidebar-footer"), "Simple"));
    await settle({ lazy: true });
    expect(container.querySelector(".su-root")).not.toBeNull();
    expect(builder()).toBeNull();
  });
});

async function openNavEntry(navButton) {
  expect(navButton).toBeTruthy();
  expect(navButton.getAttribute("aria-haspopup")).toBe("dialog");
  await click(navButton);
  await settle({ lazy: true });
  expect(picker()).not.toBeNull();
}

const pickerStudios = () => [...picker().querySelectorAll('input[type="radio"]')].map((input) => input.parentElement.textContent.trim());
const pickerModels = () => [...picker().querySelectorAll("select option")].map((option) => option.textContent);

const studioRadio = (studio) => [...picker().querySelectorAll('input[type="radio"]')].find((input) => input.parentElement.textContent.trim() === studio);

async function chooseStudio(studio) {
  await click(studioRadio(studio));
}

async function chooseTarget(studio, modelName) {
  await chooseStudio(studio);
  const select = picker().querySelector("select");
  if (modelName) {
    const option = [...select.options].find((entry) => entry.textContent === modelName);
    await changeField(select, option.value);
  }
  await click(buttonByText(picker(), "Open Prompt Builder"));
  await settle({ lazy: true });
  expect(picker()).toBeNull();
  expect(builder()).not.toBeNull();
}

describe("Prompt Builder from the main navigation (SW-7473)", () => {
  const advancedNavEntry = () => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Prompt Builder");
  const simpleNavEntry = () => [...container.querySelectorAll(".su-nav-item")].find((button) => button.textContent.trim() === "Prompt Builder");

  it("Advanced: asks for Image, Video or Character Studio and its model, then Replace opens that studio with the prompt", async () => {
    await renderApp();
    await navigate("Image");
    await openNavEntry(advancedNavEntry());
    expect(pickerStudios()).toEqual(["Image Studio", "Video Studio", "Character Studio"]);
    // Each studio offers its own models (SW-7474: the structured-prompt one too), starting on the
    // model the studio would use.
    expect(pickerModels()).toEqual(["Z-Image", "FLUX Klein", "Ideogram 4"]);
    expect(picker().querySelector("select").value).toBe("z_image_turbo");

    await chooseTarget("Video Studio", "LTX");
    expect(builderTarget()).toBe("For Video Studio · LTX");
    await pickSubjectTile();
    await returnWith("Replace prompt");

    expect(builder()).toBeNull();
    expect(container.querySelector(".video-studio")).not.toBeNull();
    expect(container.querySelector('.video-studio textarea[aria-label="Prompt"]').value).toBe(subjectPhrase);
    // The studio took the picked model too: its own button now opens the builder for it.
    await openBuilderFrom(builderButton(container.querySelector(".video-studio")));
    expect(builderTarget()).toBe("For Video Studio · LTX");
  });

  it("returns into the studio without crypto.randomUUID, as over plain-HTTP LAN mode", async () => {
    // randomUUID is defined only in a secure context; a LAN URL such as http://192.168.x.x has none.
    const real = globalThis.crypto;
    vi.stubGlobal("crypto", { getRandomValues: real.getRandomValues.bind(real), subtle: real.subtle });
    expect(globalThis.crypto.randomUUID).toBeUndefined();
    await renderApp();
    await navigate("Image");
    await openNavEntry(advancedNavEntry());
    await chooseTarget("Video Studio", "LTX");
    await pickSubjectTile();
    await returnWith("Replace prompt");

    expect(builder()).toBeNull();
    expect(container.querySelector('.video-studio textarea[aria-label="Prompt"]').value).toBe(subjectPhrase);
  });

  it("Advanced: Append lands in Character Studio's Test prompt with the picked model", async () => {
    await renderApp();
    await openNavEntry(advancedNavEntry());
    await chooseTarget("Character Studio", "FLUX Klein");
    await pickSubjectTile();
    await returnWith("Append to prompt");

    expect(builder()).toBeNull();
    const panel = container.querySelector("#character-panel-test");
    expect(panel.hidden).toBe(false);
    expect(panel.querySelector("textarea").value).toBe(
      `A clean character reference portrait, consistent identity, studio lighting, ${subjectPhrase}`,
    );
    await openBuilderFrom(builderButton(panel));
    expect(builderTarget()).toBe("For Character Studio · FLUX Klein");
  });

  it("Advanced: keeps the builder open when the page being left refuses, and delivers once it agrees", async () => {
    await renderApp();
    await navigate("Characters");
    const editor = container.querySelector(".character-editor");
    await changeField(field(editor, "Name"), "Mira revised");
    await openNavEntry(advancedNavEntry());
    await chooseTarget("Image Studio");
    await pickSubjectTile();

    await returnWith("Replace prompt");
    expect(confirmDialog().textContent).toContain("Leave Character Studio?");
    await click(buttonByText(confirmDialog(), "Keep editing"));
    await settle();
    expect(builder()).not.toBeNull();
    expect(container.querySelector(".character-editor")).toBe(editor);

    await returnWith("Replace prompt");
    await click(buttonByText(confirmDialog(), "Discard"));
    await settle({ lazy: true });
    expect(builder()).toBeNull();
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe(subjectPhrase);
  });

  it("Advanced: Exit from the nav-opened builder leaves every studio prompt unchanged", async () => {
    await renderApp();
    await navigate("Image");
    await typeInto(container.querySelector('textarea[aria-label="Prompt"]'), "Untouched");
    await openNavEntry(advancedNavEntry());
    await chooseTarget("Image Studio");
    await pickSubjectTile();
    await exitDiscarding();
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("Untouched");
  });

  it("Simple: offers Image and Video Studio only, and Replace opens the chosen Simple studio with the prompt", async () => {
    await renderApp();
    await switchToSimple();
    await openNavEntry(simpleNavEntry());
    expect(pickerStudios()).toEqual(["Image Studio", "Video Studio"]);

    await chooseTarget("Video Studio", "LTX");
    expect(builderTarget()).toBe("For Video Studio · LTX");
    await pickSubjectTile();
    await returnWith("Replace prompt");

    expect(builder()).toBeNull();
    expect(container.querySelector(".su-topbar-title strong").textContent).toBe("Video Studio");
    expect(container.querySelector("#su-video-prompt").value).toBe(subjectPhrase);
    await openBuilderFrom(builderButton());
    expect(builderTarget()).toBe("For Video Studio · LTX");
  });

  it("Simple: Append lands in the Image Studio already on screen, starting from its last-selected model", async () => {
    // The Simple Image Studio was last left on FLUX Klein.
    localStorage.setItem("sceneworks-simple-studio", JSON.stringify({ "project-1": { image: { mode: "text_to_image", model: "flux_klein" } } }));
    await renderApp();
    await switchToSimple();
    await typeInto(container.querySelector("#su-image-prompt"), "Lighthouse");
    await openNavEntry(simpleNavEntry());
    expect(picker().querySelector("select").value).toBe("flux_klein");
    await chooseTarget("Image Studio");
    expect(builderTarget()).toBe("For Image Studio · FLUX Klein");
    await pickSubjectTile();
    await returnWith("Append to prompt");
    expect(container.querySelector("#su-image-prompt").value).toBe(`Lighthouse, ${subjectPhrase}`);
  });

  it("Advanced: with no character, Character Studio is disabled with its reason and another studio is preselected", async () => {
    mockFetch({ characters: [] });
    await renderApp();
    await navigate("Characters");
    await openNavEntry(advancedNavEntry());

    const character = studioRadio("Character Studio");
    expect(character.disabled).toBe(true);
    const reason = document.getElementById(character.getAttribute("aria-describedby"));
    expect(reason.textContent).toBe("Create a character first.");
    expect(picker().contains(reason)).toBe(true);
    // Opened from Character Studio itself, the picker still starts on a studio that can take it.
    expect(studioRadio("Image Studio").checked).toBe(true);
    expect(pickerModels()).toEqual(["Z-Image", "FLUX Klein", "Ideogram 4"]);
    expect(buttonByText(picker(), "Open Prompt Builder").disabled).toBe(false);
  });

  it("Advanced: loads the models and characters itself over a page that keeps neither", async () => {
    mockFetch({ activeView: "Licenses" });
    await renderApp();
    expect(fetchedPaths().some((path) => path.endsWith("/models"))).toBe(false);
    expect(fetchedPaths().some((path) => path.endsWith("/characters"))).toBe(false);

    await openNavEntry(advancedNavEntry());
    expect(pickerModels()).toEqual(["Z-Image", "FLUX Klein", "Ideogram 4"]);
    expect(studioRadio("Character Studio").disabled).toBe(false);
    await chooseTarget("Character Studio", "FLUX Klein");
    expect(builderTarget()).toBe("For Character Studio · FLUX Klein");
  });

  it("Advanced: says the model list did not load, and Try again loads it", async () => {
    mockFetch({ activeView: "Licenses", failModels: true });
    await renderApp();
    await openNavEntry(advancedNavEntry());

    const alert = picker().querySelector('[role="alert"]');
    expect(alert.textContent).toContain("The model list did not load.");
    expect(picker().textContent).not.toContain("Download one in Models first");
    expect(pickerModels()).toEqual(["No model available"]);
    expect(buttonByText(picker(), "Open Prompt Builder").disabled).toBe(true);

    mockFetch({ activeView: "Licenses" });
    await click(buttonByText(alert, "Try again"));
    await settle();
    expect(picker().querySelector('[role="alert"]')).toBeNull();
    expect(pickerModels()).toEqual(["Z-Image", "FLUX Klein", "Ideogram 4"]);
  });

  it("Advanced: a return into Image Studio ends a text Batch so the prompt box shows the prompt", async () => {
    await renderApp();
    await navigate("Image");
    const batchToggle = () => container.querySelector(".batch-toggle");
    await click(batchToggle());
    expect(batchToggle().getAttribute("aria-pressed")).toBe("true");

    await openNavEntry(advancedNavEntry());
    await chooseTarget("Image Studio");
    await pickSubjectTile();
    await returnWith("Replace prompt");

    expect(builder()).toBeNull();
    expect(batchToggle().getAttribute("aria-pressed")).toBe("false");
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe(subjectPhrase);
  });

  it("drops a nav-opened builder on a shell switch", async () => {
    await renderApp();
    await openNavEntry(advancedNavEntry());
    await chooseTarget("Image Studio");
    await click(buttonByText(container.querySelector(".sidebar-footer"), "Simple"));
    await settle({ lazy: true });
    expect(container.querySelector(".su-root")).not.toBeNull();
    expect(builder()).toBeNull();
  });
});
