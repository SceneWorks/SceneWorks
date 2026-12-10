import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { buttonInside, changeField, FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { joinablePhrase } from "./screens/promptBuilder/buildState.js";
import { catalogView, PROMPT_BUILDER_CATALOG } from "./screens/promptBuilder/catalog.js";
import { SEARCH_RESULT_LIMIT, searchCatalog } from "./screens/promptBuilder/search.js";
import { writeWorkflowEmbedNoticeSeen } from "./workflowEmbed.js";

// SW-7472: the Prompt Builder walking skeleton, driven through the real App shell and the real
// Advanced Image Studio.
let root;
let container;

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
    if (path.endsWith("/models")) return response([{ id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" }]);
    return response([]);
  }));
});

afterEach(() => {
  resetAccessTokenForTests();
  unmountRoot(root, container);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const studioPrompt = () => container.querySelector('textarea[aria-label="Prompt"]');
const buttonByText = (scope, text) => [...scope.querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const tabs = () => [...builder().querySelectorAll('[role="tab"]')];
// A fresh build uses the Person variant, so tile titles and phrases come from that view.
const firstOption = (step) => catalogView(PROMPT_BUILDER_CATALOG, "person").stepById.get(step.id).categories[0].options[0];

async function typeInto(textarea, value) {
  const prototype = textarea instanceof window.HTMLInputElement ? window.HTMLInputElement.prototype : window.HTMLTextAreaElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(prototype, "value").set;
  await act(async () => {
    setter.call(textarea, value);
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

async function openImageStudio() {
  await act(async () => root.render(<App />));
  await settle();
  await click(buttonByText(container, "Image"));
  await settle();
  expect(studioPrompt()).not.toBeNull();
}

async function openBuilder() {
  await click(container.querySelector('button[data-tool="promptBuilder"]'));
  await settle({ lazy: true });
  expect(builder()).not.toBeNull();
}

async function showStep(title) {
  await click(tabs().find((tab) => tab.textContent.includes(title)));
}

async function pickTile(title) {
  const tile = [...builder().querySelectorAll(".prompt-builder-tile")].find((button) => button.textContent.trim() === title);
  await click(tile);
  return tile;
}

async function pickFirstTileOfEveryStep() {
  for (const step of PROMPT_BUILDER_CATALOG.steps) {
    await showStep(step.title);
    await pickTile(firstOption(step).title);
  }
  return PROMPT_BUILDER_CATALOG.steps.map((step) => joinablePhrase(firstOption(step).phrase)).join(", ");
}

async function pressEscape() {
  await act(async () => {
    builder().dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  });
  await settle();
}

describe("Prompt Builder from Advanced Image Studio (SW-7472)", () => {
  it("opens a full-window view over the whole shell with six step tabs in order", async () => {
    await openImageStudio();
    await openBuilder();
    const dialog = builder();
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(dialog.getAttribute("aria-labelledby")).toBe("prompt-builder-title");
    // Portaled outside the app shell, so it covers the sidebar and header rather than sitting in
    // the workspace; the studio stays mounted underneath.
    expect(container.contains(dialog)).toBe(false);
    expect(container.querySelector(".sidebar")).not.toBeNull();
    expect(studioPrompt()).not.toBeNull();
    expect(tabs().map((tab) => tab.textContent.replace(/^\d/, ""))).toEqual([
      "Subject", "Pose", "Clothing", "Style", "Environment", "Camera and light",
    ]);
    expect(buttonByText(dialog, "Exit")).toBeDefined();
  });

  it("Replace prompt puts every step's pick into the studio prompt in step order and closes", async () => {
    await openImageStudio();
    await openBuilder();
    const expected = await pickFirstTileOfEveryStep();
    expect(builder().querySelector(".prompt-builder-filled").textContent).toBe("6 of 6 steps filled");
    await click(buttonByText(builder(), "Replace prompt"));
    await settle();
    expect(builder()).toBeNull();
    expect(studioPrompt().value).toBe(expected);
  });

  it("Append to prompt adds the built prompt after the studio's own text", async () => {
    await openImageStudio();
    await typeInto(studioPrompt(), "A quiet portrait");
    await openBuilder();
    const subject = PROMPT_BUILDER_CATALOG.steps[0];
    await pickTile(firstOption(subject).title);
    await click(buttonByText(builder(), "Append to prompt"));
    await settle();
    expect(builder()).toBeNull();
    expect(studioPrompt().value).toBe(`A quiet portrait, ${joinablePhrase(firstOption(subject).phrase)}`);
  });

  it("keeps a step's hand-edited text while tiles are picked in other steps", async () => {
    await openImageStudio();
    await openBuilder();
    const [subject, pose] = PROMPT_BUILDER_CATALOG.steps;
    await pickTile(firstOption(subject).title);
    const subjectText = builder().querySelector("#prompt-builder-text-subject");
    await typeInto(subjectText, "a lighthouse keeper");
    await showStep("Pose");
    await pickTile(firstOption(pose).title);
    await showStep("Environment");
    await pickTile(PROMPT_BUILDER_CATALOG.stepById.get("environment").categories[0].options[1].title);
    expect(builder().querySelector("#prompt-builder-text-subject").value).toBe("a lighthouse keeper");
    await click(buttonByText(builder(), "Replace prompt"));
    await settle();
    expect(studioPrompt().value.startsWith(`a lighthouse keeper, ${joinablePhrase(firstOption(pose).phrase)}`)).toBe(true);
  });

  it("asks before Exit discards unreturned picks and leaves the studio prompt unchanged", async () => {
    await openImageStudio();
    await typeInto(studioPrompt(), "Untouched prompt");
    await openBuilder();
    await pickTile(firstOption(PROMPT_BUILDER_CATALOG.steps[0]).title);
    await click(buttonByText(builder(), "Exit"));
    await settle();
    const confirm = document.querySelector(".app-confirm-modal");
    expect(confirm.textContent).toContain("Discard this prompt build?");
    await click(buttonByText(confirm, "Keep building"));
    await settle();
    expect(builder()).not.toBeNull();
    await pressEscape();
    await click(document.querySelector(".app-confirm-modal .danger-action"));
    await settle();
    expect(builder()).toBeNull();
    expect(studioPrompt().value).toBe("Untouched prompt");
  });

  it("closes at once on Esc or Exit when nothing was picked", async () => {
    await openImageStudio();
    await typeInto(studioPrompt(), "Untouched prompt");
    await openBuilder();
    await pressEscape();
    expect(document.querySelector(".app-confirm-modal")).toBeNull();
    expect(builder()).toBeNull();
    await openBuilder();
    await click(buttonByText(builder(), "Exit"));
    await settle();
    expect(document.querySelector(".app-confirm-modal")).toBeNull();
    expect(builder()).toBeNull();
    expect(studioPrompt().value).toBe("Untouched prompt");
  });

  it("guards app navigation through the page-exit guard and closes when the studio page goes", async () => {
    await openImageStudio();
    await openBuilder();
    await pickTile(firstOption(PROMPT_BUILDER_CATALOG.steps[0]).title);
    // The builder covers the shell; dispatching on the hidden nav button stands in for any
    // navigation that reaches App's page-exit path while it is open.
    await click(buttonByText(container, "Assets"));
    await settle();
    expect(document.querySelector(".app-confirm-modal").textContent).toContain("Discard this prompt build?");
    await click(buttonByText(document.querySelector(".app-confirm-modal"), "Keep building"));
    await settle();
    expect(builder()).not.toBeNull();
    expect(studioPrompt()).not.toBeNull();
    await click(buttonByText(container, "Assets"));
    await settle();
    await click(document.querySelector(".app-confirm-modal .danger-action"));
    await settle();
    expect(builder()).toBeNull();
    expect(studioPrompt()).toBeNull();
  });

  it("keeps focus in the builder after Copy takes the clipboard fallback, so Esc still exits", async () => {
    await openImageStudio();
    await openBuilder();
    const option = firstOption(PROMPT_BUILDER_CATALOG.steps[0]);
    await pickTile(option.title);
    const clipboard = Object.getOwnPropertyDescriptor(window.navigator, "clipboard");
    Object.defineProperty(window.navigator, "clipboard", { configurable: true, value: undefined });
    // WebKitGTK's fallback path: the temporary textarea takes focus, then is removed.
    const execCommand = vi.fn(() => {
      document.querySelector("body > textarea[readonly]").focus();
      return true;
    });
    document.execCommand = execCommand;
    try {
      const copyButton = buttonByText(builder(), "Copy");
      await click(copyButton);
      await settle();
      expect(execCommand).toHaveBeenCalledWith("copy");
      expect(builder().querySelector(".prompt-builder-copy-status").textContent).toBe("Copied");
      expect(document.activeElement).toBe(copyButton);
      await act(async () => {
        document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
      });
      await settle();
      expect(document.querySelector(".app-confirm-modal")).not.toBeNull();
    } finally {
      delete document.execCommand;
      if (clipboard) Object.defineProperty(window.navigator, "clipboard", clipboard);
      else delete window.navigator.clipboard;
    }
  });

  it("exposes tiles and steps to the keyboard and screen readers", async () => {
    await openImageStudio();
    await openBuilder();
    const option = firstOption(PROMPT_BUILDER_CATALOG.steps[0]);
    const tile = [...builder().querySelectorAll(".prompt-builder-tile")].find((button) => button.textContent.trim() === option.title);
    expect(tile.tagName).toBe("BUTTON");
    expect(tile.getAttribute("aria-pressed")).toBe("false");
    await click(tile);
    expect(tile.getAttribute("aria-pressed")).toBe("true");
    await click(tile);
    expect(tile.getAttribute("aria-pressed")).toBe("false");
    const groups = [...builder().querySelectorAll('.prompt-builder-tiles[role="group"]')];
    for (const group of groups) {
      expect(builder().querySelector(`#${group.getAttribute("aria-labelledby")}`).textContent).not.toBe("");
    }
    // Each tile group announces whether it takes one pick or several.
    const describedBy = (group) => builder().querySelector(`#${group.getAttribute("aria-describedby")}`)?.textContent;
    expect(groups.map(describedBy).every((text) => text === "Pick one" || text === "Pick any")).toBe(true);
    await showStep("Clothing");
    const jewelry = [...builder().querySelectorAll('.prompt-builder-tiles[role="group"]')]
      .find((group) => builder().querySelector(`#${group.getAttribute("aria-labelledby")}`).textContent === "Jewelry");
    expect(describedBy(jewelry)).toBe("Pick any");
    await showStep("Subject");

    // Style tiles carry the existing thumbnails; their image is decorative so the title names them.
    await showStep("Style");
    const styleTile = builder().querySelector(".prompt-builder-tile img").closest("button");
    expect(styleTile.querySelector("img").getAttribute("alt")).toBe("");
    expect(styleTile.querySelector("img").getAttribute("src")).toMatch(/^\/style-thumbs\/.+\.png$/);

    // Arrow keys move between step tabs (roving tab stop).
    const [first, second] = tabs();
    await act(async () => {
      tabs()[3].dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true }));
    });
    expect(first.getAttribute("aria-selected")).toBe("true");
    expect(first.tabIndex).toBe(0);
    await act(async () => {
      first.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    });
    expect(second.getAttribute("aria-selected")).toBe("true");
    expect(document.activeElement).toBe(second);
    expect(first.tabIndex).toBe(-1);
    expect(builder().querySelector('[role="tabpanel"]').getAttribute("aria-labelledby")).toBe(second.id);
  });
});

// SW-7473: the main-navigation builder has no studio behind it whose unmounting closes it, so an
// accepted page exit has to close it itself (PR #3658 review). The builder covers the shell;
// dispatching on the hidden nav button stands in for any navigation that reaches App's page-exit
// path while it is open (a dropped workflow image's "Use this recipe", the workflow-sharing
// notice's Settings link, a project switch).
describe("Prompt Builder from the main navigation and app navigation (SW-7473)", () => {
  const navItem = (label) => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label);
  const currentPage = () => container.querySelector('.nav-item[aria-current="page"]')?.textContent;

  async function openFromNavigation() {
    await act(async () => root.render(<App />));
    await settle();
    await click(navItem("Prompt Builder"));
    await settle({ lazy: true });
    await click(buttonByText(document.querySelector(".prompt-builder-target[role='dialog']"), "Open Prompt Builder"));
    await settle({ lazy: true });
    expect(builder()).not.toBeNull();
  }

  it("a confirmed discard closes the builder and shows the page navigated to", async () => {
    await openFromNavigation();
    await pickTile(firstOption(PROMPT_BUILDER_CATALOG.steps[0]).title);
    await click(navItem("Video"));
    await settle();
    expect(document.querySelector(".app-confirm-modal").textContent).toContain("Discard this prompt build?");
    await click(buttonByText(document.querySelector(".app-confirm-modal"), "Discard"));
    await settle({ lazy: true });
    expect(builder()).toBeNull();
    expect(currentPage()).toBe("Video");
  });

  it("Keep building leaves the builder open and the page where it was", async () => {
    await openFromNavigation();
    await pickTile(firstOption(PROMPT_BUILDER_CATALOG.steps[0]).title);
    await click(navItem("Video"));
    await settle();
    await click(buttonByText(document.querySelector(".app-confirm-modal"), "Keep building"));
    await settle({ lazy: true });
    expect(builder()).not.toBeNull();
    expect(currentPage()).toBe("Assets");
  });

  it("with nothing to discard, the navigation closes the builder without asking", async () => {
    await openFromNavigation();
    await click(navItem("Video"));
    await settle({ lazy: true });
    expect(document.querySelector(".app-confirm-modal")).toBeNull();
    expect(builder()).toBeNull();
    expect(currentPage()).toBe("Video");
  });
});

describe("Prompt Builder subject variants, exclusions and search (SW-7475)", () => {
  const tileByTitle = (title) => [...builder().querySelectorAll(".prompt-builder-tile")].find((button) => button.textContent.trim() === title);
  const stepTextBox = (stepId) => builder().querySelector(`#prompt-builder-text-${stepId}`);
  const variantButtons = () => [...builder().querySelectorAll('.prompt-builder-variants button')];
  const pressedVariants = () => variantButtons().map((button) => button.getAttribute("aria-pressed"));
  const noticeItems = () => [...(builder().querySelector(".prompt-builder-notice")?.querySelectorAll("li") ?? [])].map((item) => item.textContent);
  const searchBox = () => builder().querySelector('input[type="search"]');
  const resultStepTitles = () => [...builder().querySelectorAll(".prompt-builder-result-step-title")].map((node) => node.textContent);

  it("AC1: switching Person to Woman keeps shared picks, lists the dropped ones, and leaves Style, Environment and Camera and light alone", async () => {
    await openImageStudio();
    await openBuilder();
    const group = builder().querySelector(".prompt-builder-variants");
    expect(group.getAttribute("role")).toBe("group");
    expect(builder().querySelector(`#${group.getAttribute("aria-labelledby")}`).textContent).toBe("Subject variant");
    expect(variantButtons().map((button) => button.textContent)).toEqual(["Man", "Woman", "Person"]);
    expect(pressedVariants()).toEqual(["false", "false", "true"]);

    await pickTile("Young adult");
    await pickTile("Full beard");
    expect(stepTextBox("subject").value).toBe("a person in their early twenties, a full, neatly trimmed beard");
    const styleOption = PROMPT_BUILDER_CATALOG.stepById.get("style").categories[0].options[1];
    await showStep("Style");
    await pickTile(styleOption.title);
    await showStep("Environment");
    await pickTile("Beach");
    await showStep("Camera and light");
    await pickTile("Medium shot");
    const untouched = ["style", "environment", "camera-light"].map((stepId) => stepTextBox(stepId).value);
    expect(untouched.every(Boolean)).toBe(true);

    await click(variantButtons()[1]);
    expect(pressedVariants()).toEqual(["false", "true", "false"]);
    const notice = builder().querySelector(".prompt-builder-notice");
    expect(notice.closest('[role="status"]')).not.toBeNull();
    expect(notice.textContent).toContain("Switched to Woman");
    expect(noticeItems()).toEqual(["Facial hair: Full beard (not offered for Woman)"]);
    // The kept pick re-derives in the new wording; the other steps are unchanged.
    expect(stepTextBox("subject").value).toBe("a woman in her early twenties");
    expect(["style", "environment", "camera-light"].map((stepId) => stepTextBox(stepId).value)).toEqual(untouched);
    await showStep("Subject");
    expect(tileByTitle("Young adult").getAttribute("aria-pressed")).toBe("true");
    expect(tileByTitle("Full beard")).toBeUndefined();
    expect(builder().textContent).toContain("Not offered for Woman.");

    await click(builder().querySelector('button[aria-label="Dismiss notice"]'));
    expect(builder().querySelector(".prompt-builder-notice")).toBeNull();
    expect(document.activeElement).toBe(variantButtons()[1]);

    // With no notice showing, a switch that drops nothing shows none.
    await click(variantButtons()[2]);
    expect(builder().querySelector(".prompt-builder-notice")).toBeNull();
    expect(stepTextBox("subject").value).toBe("a person in their early twenties");
  });

  it("AC1: keeps the dropped list across consecutive switches until dismissed (Man, Woman, Person)", async () => {
    await openImageStudio();
    await openBuilder();
    await click(variantButtons()[0]);
    await pickTile("Moustache");
    await pickTile("Full beard");
    // Full beard replaced Moustache (single pick); pick an outfit Woman also offers.
    await showStep("Clothing");
    await pickTile("Tailored suit");
    await click(variantButtons()[1]);
    expect(noticeItems()).toEqual(["Facial hair: Full beard (not offered for Woman)"]);
    await pickTile("Evening gown");
    // Person offers the beard again but not the gown; the earlier loss stays listed, once.
    await click(variantButtons()[2]);
    expect(pressedVariants()).toEqual(["false", "false", "true"]);
    expect(builder().querySelector(".prompt-builder-notice").textContent).toContain("Switched to Person");
    expect(noticeItems()).toEqual([
      "Facial hair: Full beard (not offered for Woman)",
      "Outfit: Evening gown (not offered for Person)",
    ]);
    // Switching back and forth again does not repeat an entry, and a switch that drops nothing
    // keeps the list.
    await click(variantButtons()[0]);
    expect(noticeItems()).toHaveLength(2);
    await click(builder().querySelector('button[aria-label="Dismiss notice"]'));
    expect(builder().querySelector(".prompt-builder-notice")).toBeNull();
  });

  it("E25: the variant switcher is native toggle buttons; arrow keys move nothing and never switch", async () => {
    await openImageStudio();
    await openBuilder();
    await pickTile("Full beard");
    for (const button of variantButtons()) {
      expect(button.tagName).toBe("BUTTON");
      expect(button.getAttribute("type")).toBe("button");
      expect(button.tabIndex).toBe(0);
    }
    // Native buttons activate on Enter and Space (a click event); arrow keys do nothing to them.
    const person = variantButtons()[2];
    person.focus();
    for (const key of ["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"]) {
      await act(async () => {
        document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
      });
    }
    expect(pressedVariants()).toEqual(["false", "false", "true"]);
    expect(builder().querySelector(".prompt-builder-notice")).toBeNull();
    expect(tileByTitle("Full beard").getAttribute("aria-pressed")).toBe("true");
    // A browser turns Enter or Space on a focused native button into this click (jsdom does not
    // synthesize that activation, so the test sends the click itself).
    const woman = variantButtons()[1];
    woman.focus();
    await click(woman);
    expect(pressedVariants()).toEqual(["false", "true", "false"]);
    expect(noticeItems()).toEqual(["Facial hair: Full beard (not offered for Woman)"]);
    // Back to Person, which drops nothing: the loss stays listed until the user dismisses it.
    await click(variantButtons()[2]);
    expect(builder().querySelector(".prompt-builder-notice").textContent).toContain("Switched to Person");
    expect(noticeItems()).toEqual(["Facial hair: Full beard (not offered for Woman)"]);
  });

  it("AC2: allows an excluded combination picked by hand and warns, naming both sides", async () => {
    await openImageStudio();
    await openBuilder();
    const warnings = () => builder().querySelector("#prompt-builder-conflicts");
    expect(warnings().getAttribute("role")).toBe("status");
    expect(warnings().textContent).toBe("");

    await pickTile("Copper red");
    await pickTile("Shaved head");
    expect(tileByTitle("Shaved head").getAttribute("aria-pressed")).toBe("true");
    expect(tileByTitle("Copper red").getAttribute("aria-pressed")).toBe("true");
    expect(warnings().textContent).toContain('"Shaved head" and Hair colour "Copper red" exclude each other.');
    for (const title of ["Shaved head", "Copper red"]) {
      expect(tileByTitle(title).classList.contains("conflicted")).toBe(true);
      expect(tileByTitle(title).getAttribute("aria-describedby")).toBe("prompt-builder-conflicts");
    }
    expect(tileByTitle("Young adult").hasAttribute("aria-describedby")).toBe(false);

    // A pair across steps is reported the same way.
    await showStep("Clothing");
    await pickTile("Barefoot");
    await showStep("Environment");
    await pickTile("Snowfall");
    expect(warnings().textContent).toContain('"Barefoot" and "Snowfall" exclude each other.');

    await showStep("Subject");
    await pickTile("Shaved head");
    expect(warnings().textContent).not.toContain("Shaved head");
    expect(warnings().querySelectorAll(".prompt-builder-conflict")).toHaveLength(1);
  });

  it("AC3: search filters options across all six steps by title and phrase, grouped by step, with clear and Esc", async () => {
    await openImageStudio();
    await openBuilder();
    expect(searchBox().getAttribute("aria-label")).toBe("Search options in every step");

    // "mossy" is only in the forest clearing's phrase.
    await typeInto(searchBox(), "mossy");
    expect(builder().querySelector('[role="tabpanel"]')).toBeNull();
    expect(builder().querySelector('[role="region"][aria-label="Search results"]')).not.toBeNull();
    expect(resultStepTitles()).toContain("Environment");
    await click(tileByTitle("Forest clearing"));
    expect(tileByTitle("Forest clearing").getAttribute("aria-pressed")).toBe("true");
    expect(stepTextBox("environment").value).toBe("in a mossy forest clearing");

    // Titles match too, and results span steps in step order.
    await typeInto(searchBox(), "close");
    expect(resultStepTitles()).toEqual(expect.arrayContaining(["Pose", "Camera and light"]));
    const order = PROMPT_BUILDER_CATALOG.steps.map((step) => step.title);
    expect(resultStepTitles()).toEqual(order.filter((title) => resultStepTitles().includes(title)));
    expect(tileByTitle("Eyes closed")).toBeDefined();
    expect(tileByTitle("Close-up")).toBeDefined();
    expect(builder().querySelector(".prompt-builder-result-count").textContent).toMatch(/^\d+ options match$/);

    await typeInto(searchBox(), "zzz no such thing");
    expect(builder().querySelector(".prompt-builder-result-count").textContent).toBe('No options match "zzz no such thing".');
    expect(resultStepTitles()).toEqual([]);

    // Esc clears the search first and keeps the builder open.
    await act(async () => {
      searchBox().dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    await settle();
    expect(document.querySelector(".app-confirm-modal")).toBeNull();
    expect(builder()).not.toBeNull();
    expect(searchBox().value).toBe("");
    expect(builder().querySelector('[role="tabpanel"]')).not.toBeNull();
    // The match count is a status region that stays mounted, so screen readers hear each change.
    expect(builder().querySelector(".prompt-builder-result-count").getAttribute("role")).toBe("status");
    expect(builder().querySelector(".prompt-builder-result-count").textContent).toBe("");

    await typeInto(searchBox(), "beach");
    await click(builder().querySelector('button[aria-label="Clear search"]'));
    expect(searchBox().value).toBe("");
    expect(document.activeElement).toBe(searchBox());

    // Choosing a step tab leaves the search for that step.
    await typeInto(searchBox(), "beach");
    await showStep("Pose");
    expect(searchBox().value).toBe("");
    expect(builder().querySelector('[role="tabpanel"]').getAttribute("aria-labelledby")).toBe("prompt-builder-tab-pose");
  });

  it("AC3: caps rendered matches and says how many matched, in the status region", async () => {
    await openImageStudio();
    await openBuilder();
    await typeInto(searchBox(), "a");
    const status = builder().querySelector(".prompt-builder-result-count");
    expect(status.getAttribute("role")).toBe("status");
    const total = searchCatalog(PROMPT_BUILDER_CATALOG, "person", "a").total;
    expect(total).toBeGreaterThan(SEARCH_RESULT_LIMIT);
    expect(status.textContent).toBe(`Showing ${SEARCH_RESULT_LIMIT} of ${total} matching options. Refine your search to see the rest.`);
    const results = builder().querySelector('[role="region"][aria-label="Search results"]');
    expect(results.querySelectorAll(".prompt-builder-tile")).toHaveLength(SEARCH_RESULT_LIMIT);
    // A narrower query under the cap shows every match and a plain count.
    await typeInto(searchBox(), "mossy");
    expect(status.textContent).toMatch(/^\d+ options? match(es)?$/);
  });
});

describe("Prompt Builder lifetime behind the access gate (SW-7472)", () => {
  beforeEach(() => {
    window.localStorage.setItem("sceneworks-token", "remote-token");
    vi.stubGlobal("fetch", vi.fn(async (url) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) return response({ status: "ok", authRequired: true });
      if (path.endsWith("/access")) return response({ authRequired: true });
      if (path.endsWith("/auth/verify")) return response({ ok: true });
      if (path.endsWith("/files/ticket")) return response({ ticket: "media-ticket", expiresInSeconds: 300 });
      if (path.endsWith("/projects")) return response([{ id: "project-1", name: "Noir" }]);
      if (path.endsWith("/ui-preferences")) return response({ simpleUi: false });
      if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
      if (path.endsWith("/models")) return response([{ id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" }]);
      return response([]);
    }));
  });

  it("drops the builder when the gate locks, so it never comes back aimed at the unmounted studio", async () => {
    await openImageStudio();
    await openBuilder();
    const subject = firstOption(PROMPT_BUILDER_CATALOG.steps[0]);
    await pickTile(subject.title);

    // Lock (a 401 or token change does the same): the gate replaces the shell, and the studio
    // and the builder unmount.
    await click(buttonInside(document.body, "Lock"));
    await settle();
    expect(document.body.querySelector("#token")).not.toBeNull();
    expect(builder()).toBeNull();

    await changeField(document.body.querySelector("#token"), "remote-token");
    await click(buttonInside(document.body, "Unlock"));
    await settle({ lazy: true });

    // A fresh studio mounts; the old launch is gone rather than reappearing empty with a return
    // into the dead studio's prompt state.
    expect(studioPrompt()).not.toBeNull();
    expect(builder()).toBeNull();
    await typeInto(studioPrompt(), "After unlock");
    await openBuilder();
    // The lock closed the builder without asking, so its session kept the pick (SW-7477, E19).
    const tile = [...builder().querySelectorAll(".prompt-builder-tile")].find((button) => button.textContent.trim() === subject.title);
    expect(tile.getAttribute("aria-pressed")).toBe("true");
    await click(buttonByText(builder(), "Append to prompt"));
    await settle();
    expect(studioPrompt().value).toBe(`After unlock, ${joinablePhrase(subject.phrase)}`);
  });
});

// PR #3658 security review: a session holds draft prompt text, so the public preferences read
// paints the shell without sessions, and they come from the token-gated private read after sign-in.
describe("Prompt Builder sessions behind the access gate (SW-7477)", () => {
  const SESSIONS_PATH = "/api/v1/ui-preferences/private";
  const session = (variant, updatedAt) => ({ version: 1, variant, selections: {}, edits: {}, updatedAt });
  let requests;

  beforeEach(() => {
    requests = [];
    vi.stubGlobal("fetch", vi.fn(async (url, options = {}) => {
      const path = new URL(url).pathname;
      const token = new Headers(options.headers ?? {}).get("X-SceneWorks-Token") ?? "";
      const method = options.method ?? "GET";
      requests.push({ path, method, token, body: options.body ? JSON.parse(options.body) : null });
      if (path.endsWith("/health")) return response({ status: "ok", authRequired: true });
      if (path.endsWith("/access")) return response({ authRequired: true });
      if (path.endsWith("/auth/verify")) return response({ ok: true });
      if (path.endsWith("/files/ticket")) return response({ ticket: "media-ticket", expiresInSeconds: 300 });
      if (path === SESSIONS_PATH) {
        if (token !== "remote-token") {
          return { ok: false, status: 401, json: async () => ({ detail: "SceneWorks access token required", authRequired: true }) };
        }
        return response({ promptBuilderSessions: { "advanced-image": session("man", 200) } });
      }
      // The public read: no sessions, as the server sends it.
      if (path.endsWith("/ui-preferences")) return response(method === "PUT" ? {} : { simpleUi: false });
      if (path.endsWith("/projects")) return response([{ id: "project-1", name: "Noir" }]);
      if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
      if (path.endsWith("/models")) return response([{ id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" }]);
      return response([]);
    }));
  });

  const sessionPuts = () => requests.filter((request) => request.method === "PUT" && request.body?.promptBuilderSessions);

  it("a paint before sign-in uploads no cached session; after sign-in the server's newer session restores", async () => {
    // This browser's cache holds an older build for Image Studio than the server's.
    localStorage.setItem("sceneworks-prompt-builder-sessions", JSON.stringify({ "advanced-image": session("woman", 100) }));
    await act(async () => root.render(<App />));
    await settle({ lazy: true });
    expect(document.body.querySelector("#token")).not.toBeNull();
    // The public read happened; the sessions were neither read nor reconciled against it.
    expect(requests.some((request) => request.path.endsWith("/ui-preferences") && request.method === "GET")).toBe(true);
    expect(requests.some((request) => request.path === SESSIONS_PATH)).toBe(false);
    expect(sessionPuts()).toEqual([]);

    await changeField(document.body.querySelector("#token"), "remote-token");
    await click(buttonInside(document.body, "Unlock"));
    await settle({ lazy: true });
    await vi.waitFor(() => expect(JSON.parse(localStorage.getItem("sceneworks-prompt-builder-sessions"))["advanced-image"].variant).toBe("man"));
    expect(requests.filter((request) => request.path === SESSIONS_PATH).every((request) => request.token === "remote-token")).toBe(true);
    // The cached build was older than the server's, so nothing went back.
    expect(sessionPuts()).toEqual([]);

    await click(buttonByText(container, "Image"));
    await settle();
    await openBuilder();
    expect(builder().querySelector('.prompt-builder-variant[aria-pressed="true"]').textContent).toBe("Man");
  });

  it("a cache-only session is sent once the authenticated read shows the server lacks it", async () => {
    const cached = session("woman", 100);
    localStorage.setItem("sceneworks-prompt-builder-sessions", JSON.stringify({ "simple-video": cached }));
    await act(async () => root.render(<App />));
    await settle({ lazy: true });
    expect(sessionPuts()).toEqual([]);

    await changeField(document.body.querySelector("#token"), "remote-token");
    await click(buttonInside(document.body, "Unlock"));
    await settle({ lazy: true });
    await vi.waitFor(() => expect(sessionPuts()).toHaveLength(1));
    expect(sessionPuts()[0]).toMatchObject({ token: "remote-token", body: { promptBuilderSessions: { "simple-video": cached } } });
    expect(JSON.parse(localStorage.getItem("sceneworks-prompt-builder-sessions"))).toEqual({
      "simple-video": cached,
      "advanced-image": session("man", 200),
    });
  });
});
