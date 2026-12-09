import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { buttonInside, changeField, FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { joinablePhrase } from "./screens/promptBuilder/buildState.js";
import { PROMPT_BUILDER_CATALOG } from "./screens/promptBuilder/catalog.js";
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
const firstOption = (step) => step.categories[0].options[0];

async function typeInto(textarea, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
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
    const groups = [...builder().querySelectorAll('[role="group"]')];
    for (const group of groups) {
      expect(builder().querySelector(`#${group.getAttribute("aria-labelledby")}`).textContent).not.toBe("");
    }
    // Each tile group announces whether it takes one pick or several.
    const describedBy = (group) => builder().querySelector(`#${group.getAttribute("aria-describedby")}`)?.textContent;
    expect(groups.map(describedBy).every((text) => text === "Pick one" || text === "Pick any")).toBe(true);
    await showStep("Clothing");
    const accessories = [...builder().querySelectorAll('[role="group"]')]
      .find((group) => builder().querySelector(`#${group.getAttribute("aria-labelledby")}`).textContent === "Accessories");
    expect(describedBy(accessories)).toBe("Pick any");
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
    await pickTile(subject.title);
    await click(buttonByText(builder(), "Append to prompt"));
    await settle();
    expect(studioPrompt().value).toBe(`After unlock, ${joinablePhrase(subject.phrase)}`);
  });
});
