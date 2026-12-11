import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { appConfirm } from "../../appConfirm.jsx";
import { AppStaticContext } from "../../context/AppContext.js";
import { PROMPT_BUILDER_SESSIONS_STORAGE_KEY, seedPromptBuilderSessionsFromServer } from "../../promptBuilderSessionStore.js";
import { click, mountRoot, settle, unmountRoot } from "../../testUtils/dom.js";
import { resetNavigationPreferenceQueueForTests } from "../../uiPreferences.js";
import { catalogView, PROMPT_BUILDER_CATALOG } from "./catalog.js";
import { DISCARD_PROMPT_BUILD_CONFIRM, PromptBuilderScreen } from "./PromptBuilderScreen.jsx";
import { promptBuilderSessionKey, resetPromptBuilderSessionWritesForTests, writePromptBuilderSession } from "./persistence.js";
import { PROMPT_BUILDER_SHELLS, promptBuilderTargetStudios } from "./promptBuilderTargets.js";
import { REPLACE_BUILD_CONFIRM } from "./SavedBuildsDialog.jsx";

// SW-7477 (E19 session restore, E20 saved builds), driven through the real screen. The server is a
// fetch stub: saved builds live in it as JSON (so every save and load crosses serialization), and
// the UI-preferences PUTs are recorded.
vi.mock("../../appConfirm.jsx", () => {
  const appConfirm = vi.fn(() => Promise.resolve(false));
  return { appConfirm, useConfirm: () => appConfirm, ConfirmHost: () => null };
});

const IMAGE = { studio: "image", studioLabel: "Image Studio", shell: "advanced" };
const VIDEO = { studio: "video", studioLabel: "Video Studio", shell: "advanced" };
const SIMPLE_IMAGE = { studio: "image", studioLabel: "Image Studio", shell: "simple" };

const woman = catalogView(PROMPT_BUILDER_CATALOG, "woman");
const subjectStep = woman.steps[0];
const subjectCategory = subjectStep.categories[0];
const subjectOption = subjectCategory.options[0];
const offStep = woman.steps[1];
const offCategory = offStep.categories[0];
const editedStep = woman.steps[woman.steps.length - 1];

const NAME_TAKEN = "Another saved build already has this name (letter case is ignored); choose a different name";

let root;
let container;
let server;

function fakeServer() {
  const builds = [];
  const preferencePuts = [];
  // `preferencePuts` holds the UI-preference PUTs the server stored; `preferenceRequests` every one
  // it received. With `holdPreferences` set, a PUT gets no answer until `releasePreferences()`.
  const preferenceRequests = [];
  const held = [];
  const state = { failPreferences: false, holdPreferences: false };
  const json = (status, payload) => new Response(JSON.stringify(payload), { status, headers: { "Content-Type": "application/json" } });
  const fetch = vi.fn(async (url, init = {}) => {
    const { pathname } = new URL(String(url), "http://localhost");
    const method = init.method ?? "GET";
    const body = init.body ? JSON.parse(init.body) : null;
    if (pathname === "/api/v1/ui-preferences" && method === "PUT") {
      preferenceRequests.push(body);
      const answer = () => {
        if (state.failPreferences) return json(503, { detail: "unavailable" });
        preferencePuts.push(body);
        return json(200, body);
      };
      if (state.holdPreferences) return new Promise((resolve) => held.push(() => resolve(answer())));
      return answer();
    }
    if (pathname === "/api/v1/prompt-builds" && method === "GET") return json(200, builds);
    if (pathname === "/api/v1/prompt-builds" && method === "POST") {
      // Like the server: a random id, and names unique ignoring case.
      if (builds.some((entry) => entry.name.toLowerCase() === body.name.trim().toLowerCase())) return json(400, { detail: NAME_TAKEN });
      const entry = { id: `build_${builds.length + 1}`, name: body.name.trim(), scope: "global", build: body.build };
      builds.push(entry);
      return json(201, entry);
    }
    return json(404, { detail: "not stubbed" });
  });
  vi.stubGlobal("fetch", fetch);
  // Answers the oldest held PUT.
  const answerPreferencePut = async () => {
    await act(async () => {
      held.shift()?.();
    });
    await settle();
  };
  return { builds, preferencePuts, preferenceRequests, held, fetch, state, answerPreferencePut };
}

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  localStorage.clear();
  resetPromptBuilderSessionWritesForTests();
  server = fakeServer();
  appConfirm.mockReset();
  appConfirm.mockImplementation(() => Promise.resolve(false));
});

afterEach(async () => {
  if (root) await unmountRoot(root, container);
  root = null;
  await resetNavigationPreferenceQueueForTests();
  resetPromptBuilderSessionWritesForTests();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

let onClose;
// `guards` collects the page-exit guards the builder registers, so a test can run them as App's
// navigation does.
async function open(launch, { guards = [] } = {}) {
  if (root) await unmountRoot(root, container);
  ({ root, container } = mountRoot());
  onClose = vi.fn();
  const registerLeaveGuard = (guard) => {
    guards.push(guard);
    return () => {};
  };
  await act(async () => {
    root.render(
      <AppStaticContext.Provider value={{ registerLeaveGuard }}>
        <PromptBuilderScreen launch={{ ...launch, onReturn: vi.fn() }} onClose={onClose} />
      </AppStaticContext.Provider>,
    );
  });
}
async function close() {
  await unmountRoot(root, container);
  root = null;
  await settle();
}

const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const byLabel = (label) => document.querySelector(`button[aria-label="${label}"]`);
const buttonByText = (scope, text) => [...scope.querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const tile = (title) => [...builder().querySelectorAll(".prompt-builder-tile")].find((button) => button.textContent.trim() === title);
const stepTextBox = (stepId) => builder().querySelector(`#prompt-builder-text-${stepId}`);
const showStep = (title) => click([...builder().querySelectorAll('[role="tab"]')].find((tab) => tab.textContent.includes(title)));
const variantPressed = () => builder().querySelector('.prompt-builder-variant[aria-pressed="true"]').textContent;
const pressed = (label) => byLabel(label).getAttribute("aria-pressed");
const notice = () => [...builder().querySelectorAll(".prompt-builder-notice")].map((node) => node.textContent).join(" ");
const storedSessions = () => JSON.parse(localStorage.getItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY) ?? "{}");
// A stored session is the build plus the `updatedAt` stamp of its write.
const unstamped = ({ updatedAt: _updatedAt, ...build }) => build;
const position = () => builder().querySelector(".prompt-builder-roll-position").textContent;

async function typeInto(element, value) {
  const proto = element.tagName === "INPUT" ? window.HTMLInputElement.prototype : window.HTMLTextAreaElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value").set;
  await act(async () => {
    setter.call(element, value);
    element.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

// Woman, one subject pick pinned, the variant pinned, a category Off, and a hand-edited step.
async function makePinnedBuild() {
  await click(buttonByText(builder(), "Woman"));
  await click(tile(subjectOption.title));
  await click(byLabel(`Pin ${subjectOption.title} in ${subjectCategory.title}`));
  await click(byLabel("Pin subject variant"));
  await showStep(offStep.title);
  await click(byLabel(`${offCategory.title}: Off`));
  await typeInto(stepTextBox(editedStep.id), "soft window light, golden hour");
  await showStep(subjectStep.title);
}

async function expectPinnedBuildShown() {
  expect(variantPressed()).toBe("Woman");
  expect(tile(subjectOption.title).getAttribute("aria-pressed")).toBe("true");
  expect(pressed(`Pin ${subjectOption.title} in ${subjectCategory.title}`)).toBe("true");
  expect(pressed("Pin subject variant")).toBe("true");
  await showStep(offStep.title);
  expect(pressed(`${offCategory.title}: Off`)).toBe("true");
  await showStep(subjectStep.title);
  expect(stepTextBox(editedStep.id).value).toBe("soft window light, golden hour");
  expect(stepTextBox(subjectStep.id).value).not.toBe("");
}

describe("Prompt Builder session restore (SW-7477, E19)", () => {
  it("keys the session by shell and studio id, never by model or display label", () => {
    expect(promptBuilderSessionKey({ ...IMAGE, model: { id: "z_image_turbo" } })).toBe("advanced-image");
    expect(promptBuilderSessionKey({ ...IMAGE, model: { id: "flux_dev" } })).toBe("advanced-image");
    expect(promptBuilderSessionKey({ ...IMAGE, studioLabel: "Bildstudio" })).toBe("advanced-image");
    expect(promptBuilderSessionKey(SIMPLE_IMAGE)).toBe("simple-image");
    expect(promptBuilderSessionKey({ studio: "character", shell: "advanced" })).toBe("advanced-character");
    expect(promptBuilderSessionKey({ studioLabel: "Image Studio", shell: "advanced" })).toBeNull();
    expect(promptBuilderSessionKey({ studio: "audio", shell: "advanced" })).toBeNull();
    // The main-navigation targets carry the same ids, so their launches share the studio's session.
    for (const shell of PROMPT_BUILDER_SHELLS) {
      const targets = promptBuilderTargetStudios(shell);
      expect(targets.length).toBeGreaterThan(0);
      for (const target of targets) expect(promptBuilderSessionKey({ studio: target.studio, shell })).toBe(`${shell}-${target.studio}`);
    }
  });

  it("AC1: reopening for the same target studio restores selections, step text, variant, pins and states; other studios start fresh", async () => {
    await open(IMAGE);
    await makePinnedBuild();
    await close();

    await open(IMAGE);
    await expectPinnedBuildShown();
    expect(notice()).toContain("Restored your last build for Image Studio.");

    await open(VIDEO);
    expect(variantPressed()).toBe("Person");
    expect(stepTextBox(editedStep.id).value).toBe("");
    await open(SIMPLE_IMAGE);
    expect(variantPressed()).toBe("Person");
    expect(stepTextBox(subjectStep.id).value).toBe("");
  });

  it("AC1: the session is stored with the UI preferences and a relaunch restores it from the server copy", async () => {
    await open(IMAGE);
    await makePinnedBuild();
    await close();
    // The close flushed the durable write: a merge-per-studio PUT of the Image Studio session.
    const put = server.preferencePuts.at(-1);
    expect(Object.keys(put)).toEqual(["promptBuilderSessions"]);
    expect(put.promptBuilderSessions["advanced-image"]).toEqual(storedSessions()["advanced-image"]);
    expect(put.promptBuilderSessions["advanced-image"]).not.toHaveProperty("history");

    // A relaunch: the desktop origin starts with empty localStorage, and App seeds it from the GET.
    localStorage.clear();
    seedPromptBuilderSessionsFromServer(put.promptBuilderSessions);
    await open(IMAGE);
    await expectPinnedBuildShown();
  });

  it("does not store roll history: rolls survive as picks, but a reopened builder has no rolls", async () => {
    await open(IMAGE);
    await click(buttonByText(builder(), "Roulette"));
    expect(position()).toBe("Roll 1 of 1");
    const rolled = stepTextBox(subjectStep.id).value;
    await close();
    await open(IMAGE);
    expect(position()).toBe("No rolls yet");
    expect(stepTextBox(subjectStep.id).value).toBe(rolled);
    expect(JSON.stringify(storedSessions())).not.toMatch(/roll\s*1|history/i);
  });

  it("a restored session is not unsaved work until changed; a confirmed discard puts the session back", async () => {
    await open(IMAGE);
    await click(tile(catalogView(PROMPT_BUILDER_CATALOG, "person").steps[0].categories[0].options[0].title));
    await close();

    // Restored and untouched: Exit closes at once, and Clear all is still offered.
    await open(IMAGE);
    const restored = storedSessions()["advanced-image"];
    expect(buttonByText(builder(), "Clear all").disabled).toBe(false);
    await click(buttonByText(builder(), "Exit"));
    expect(appConfirm).not.toHaveBeenCalled();
    expect(onClose).toHaveBeenCalledTimes(1);

    // Changed: Exit asks. Keeping the build keeps the change stored as the session.
    await open(IMAGE);
    await click(tile(catalogView(PROMPT_BUILDER_CATALOG, "person").steps[0].categories[0].options[1].title));
    await click(buttonByText(builder(), "Exit"));
    expect(appConfirm).toHaveBeenCalledWith(DISCARD_PROMPT_BUILD_CONFIRM);
    expect(onClose).not.toHaveBeenCalled();
    expect(storedSessions()["advanced-image"]).not.toEqual(restored);

    // Discarding puts the session back to what this visit restored, once the builder closes.
    appConfirm.mockImplementation(() => Promise.resolve(true));
    await click(buttonByText(builder(), "Exit"));
    expect(onClose).toHaveBeenCalledTimes(1);
    await close();
    expect(unstamped(storedSessions()["advanced-image"])).toEqual(unstamped(restored));
  });

  it("a discard confirmed for app navigation waits for the navigation: a later guard's refusal keeps the build", async () => {
    const guards = [];
    const personSubject = catalogView(PROMPT_BUILDER_CATALOG, "person").steps[0].categories[0].options;
    await open(IMAGE, { guards });
    await click(tile(personSubject[0].title));
    const changed = storedSessions()["advanced-image"];
    expect(changed.selections).not.toEqual({});

    // The builder's guard asks and the user discards; a page guard after it refuses the move.
    appConfirm.mockImplementation(() => Promise.resolve(true));
    let decision;
    await act(async () => {
      decision = await guards[0]();
    });
    expect(appConfirm).toHaveBeenCalledWith(DISCARD_PROMPT_BUILD_CONFIRM);
    expect(decision).toBe(true);
    // Nothing unmounted the builder: it is still open, and its build is still the session.
    expect(builder()).not.toBeNull();
    expect(storedSessions()["advanced-image"]).toEqual(changed);
    expect(tile(personSubject[0].title).getAttribute("aria-pressed")).toBe("true");

    // Working on cancels the earlier discard: closing now keeps the build.
    await click(tile(personSubject[1].title));
    const kept = storedSessions()["advanced-image"];
    await close();
    expect(storedSessions()["advanced-image"]).toEqual(kept);
    expect(unstamped(kept)).not.toEqual(unstamped(changed));

    // A discard whose navigation goes through (the builder unmounts) puts the session back.
    await open(IMAGE, { guards });
    await click(tile(personSubject[2].title));
    await act(async () => {
      await guards.at(-1)();
    });
    await close();
    expect(unstamped(storedSessions()["advanced-image"])).toEqual(unstamped(kept));
  });

  it("reports picks, pins and states the catalog no longer has, and an unreadable session", async () => {
    localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify({
      "advanced-image": {
        version: 1,
        variant: "woman",
        selections: { [subjectCategory.id]: [subjectOption.id, "retired-option"], "retired-category": ["old"] },
        edits: {},
        roulette: { variantPinned: false, categoryStates: { "retired-category": "pinned" }, pinnedOptions: { [subjectCategory.id]: ["retired-option"] } },
      },
      "advanced-video": { version: 9 },
    }));
    await open(IMAGE);
    expect(tile(subjectOption.title).getAttribute("aria-pressed")).toBe("true");
    const text = notice();
    expect(text).toContain("Restored your last build for Image Studio. These 4 items were left out:");
    expect(text).toContain(`${subjectCategory.title}: retired-option (no longer in the catalog)`);
    expect(text).toContain("retired-category: old (its category is no longer in the catalog)");
    expect(text).toContain("retired-category Roulette state (its category is no longer in the catalog)");
    expect(text).toContain(`${subjectCategory.title}: retired-option pin (the option is not picked)`);

    await open(VIDEO);
    expect(notice()).toContain("Your last build for Video Studio could not be restored. The saved build uses format version 9");
    expect(variantPressed()).toBe("Person");
  });

  it("the launch seed keeps the newer of the cached and server session per studio, keeps cache-only studios, and sends the newer cached ones", async () => {
    const session = (variant, updatedAt) => ({ version: 1, variant, selections: {}, edits: {}, updatedAt });
    localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify({
      "advanced-image": session("woman", 200),
      "advanced-video": session("woman", 100),
      "simple-image": session("man", 50),
    }));
    seedPromptBuilderSessionsFromServer({
      "advanced-image": session("man", 100),
      "advanced-video": session("man", 300),
      "advanced-character": session("man", 10),
    });
    expect(storedSessions()).toEqual({
      "advanced-image": session("woman", 200),
      "advanced-video": session("man", 300),
      "simple-image": session("man", 50),
      "advanced-character": session("man", 10),
    });
    await resetNavigationPreferenceQueueForTests();
    expect(server.preferencePuts).toEqual([{
      promptBuilderSessions: { "advanced-image": session("woman", 200), "simple-image": session("man", 50) },
    }]);

    await open(IMAGE);
    expect(variantPressed()).toBe("Woman");
  });

  it("the launch seed sends every cached session when the authenticated read says the server has none", async () => {
    const session = (variant, updatedAt) => ({ version: 1, variant, selections: {}, edits: {}, updatedAt });
    const cached = { "advanced-image": session("woman", 200), "simple-video": session("man", 50) };
    localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify(cached));
    seedPromptBuilderSessionsFromServer({});
    expect(storedSessions()).toEqual(cached);
    await resetNavigationPreferenceQueueForTests();
    expect(server.preferencePuts).toEqual([{ promptBuilderSessions: cached }]);

    await open(IMAGE);
    expect(variantPressed()).toBe("Woman");
  });

  it("the launch seed reconciles and sends nothing when the server's sessions are unknown", async () => {
    const session = (variant, updatedAt) => ({ version: 1, variant, selections: {}, edits: {}, updatedAt });
    const cached = { "advanced-image": session("woman", 200) };
    localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify(cached));
    seedPromptBuilderSessionsFromServer(undefined);
    seedPromptBuilderSessionsFromServer(null);
    expect(storedSessions()).toEqual(cached);
    await resetNavigationPreferenceQueueForTests();
    expect(server.preferenceRequests).toEqual([]);
  });

  it("the launch seed sends nothing when neither the cache nor the server has a session", async () => {
    seedPromptBuilderSessionsFromServer({});
    expect(storedSessions()).toEqual({});
    await resetNavigationPreferenceQueueForTests();
    expect(server.preferenceRequests).toEqual([]);
  });

  it("the launch seed lets a present server map that is newer everywhere win, and sends nothing back", async () => {
    const session = (variant, updatedAt) => ({ version: 1, variant, selections: {}, edits: {}, updatedAt });
    localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify({ "advanced-image": session("woman", 100) }));
    const serverSessions = { "advanced-image": session("man", 200), "advanced-video": session("man", 10) };
    seedPromptBuilderSessionsFromServer(serverSessions);
    expect(storedSessions()).toEqual(serverSessions);
    await resetNavigationPreferenceQueueForTests();
    expect(server.preferenceRequests).toEqual([]);

    await open(IMAGE);
    expect(variantPressed()).toBe("Man");
  });

  it("sends each change at once, coalesces changes made while a PUT is in flight into one pending PUT, and the final state reaches the server", async () => {
    server.state.holdPreferences = true;
    await open(IMAGE);
    // The first change goes out in the same turn it is made: no timer stands between them.
    await click(buttonByText(builder(), "Woman"));
    expect(server.preferenceRequests).toHaveLength(1);

    // Rapid changes while it is in flight send nothing yet.
    await click(tile(subjectOption.title));
    await click(byLabel("Pin subject variant"));
    await typeInto(stepTextBox(editedStep.id), "soft window light, golden hour");
    expect(server.preferenceRequests).toHaveLength(1);

    // When it settles, ONE request carries everything changed meanwhile, at once.
    await server.answerPreferencePut();
    expect(server.preferenceRequests).toHaveLength(2);
    expect(server.preferenceRequests[1].promptBuilderSessions["advanced-image"]).toEqual(storedSessions()["advanced-image"]);
    await server.answerPreferencePut();
    expect(server.preferenceRequests).toHaveLength(2);
    expect(server.preferencePuts.at(-1).promptBuilderSessions["advanced-image"]).toEqual(storedSessions()["advanced-image"]);

    // Closing with everything confirmed sends nothing more.
    await close();
    expect(server.preferenceRequests).toHaveLength(2);

    // A write sends synchronously, before it returns, and arms no timer.
    const setTimeoutSpy = vi.spyOn(globalThis, "setTimeout");
    try {
      writePromptBuilderSession("advanced-video", { version: 1, variant: "man" });
      expect(server.preferenceRequests).toHaveLength(3);
      // jsdom's localStorage queues its own `storage` event with a timer; nothing else may.
      const timers = setTimeoutSpy.mock.calls.filter(([callback]) => !/_dispatchStorageEvent/.test(callback?.name ?? ""));
      expect(timers).toEqual([]);
    } finally {
      setTimeoutSpy.mockRestore();
    }
  });

  it("sends the unconfirmed sessions with keepalive when the page is hidden or unloaded, past a PUT in flight", async () => {
    server.state.holdPreferences = true;
    const keepaliveBodies = () => server.fetch.mock.calls
      .filter(([, init]) => init?.keepalive === true)
      .map(([, init]) => JSON.parse(init.body).promptBuilderSessions);
    await open(IMAGE);
    await click(buttonByText(builder(), "Woman"));
    await click(tile(subjectOption.title));
    expect(server.preferenceRequests).toHaveLength(1);

    await act(async () => {
      window.dispatchEvent(new Event("pagehide"));
    });
    expect(keepaliveBodies()).toHaveLength(1);
    expect(keepaliveBodies()[0]["advanced-image"]).toEqual(storedSessions()["advanced-image"]);

    await open(VIDEO);
    await click(buttonByText(builder(), "Man"));
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "hidden" });
    try {
      await act(async () => {
        document.dispatchEvent(new Event("visibilitychange"));
      });
    } finally {
      delete document.visibilityState;
    }
    expect(keepaliveBodies()).toHaveLength(2);
    expect(keepaliveBodies()[1]["advanced-video"]).toEqual(storedSessions()["advanced-video"]);
  });

  it("keeps a session whose PUT failed and sends it again on the next flush", async () => {
    server.state.failPreferences = true;
    await open(IMAGE);
    await click(buttonByText(builder(), "Woman"));
    await close();
    expect(server.preferenceRequests.length).toBeGreaterThan(0);
    expect(server.preferencePuts).toEqual([]);

    // The next flush (here, the next builder closing) carries the failed session.
    server.state.failPreferences = false;
    await open(VIDEO);
    await close();
    expect(server.preferencePuts).toHaveLength(1);
    expect(server.preferencePuts[0].promptBuilderSessions["advanced-image"]).toEqual(storedSessions()["advanced-image"]);

    // Stored now: a further flush has nothing to send.
    await open(VIDEO);
    await close();
    expect(server.preferencePuts).toHaveLength(1);
  });
});

describe("Prompt Builder saved builds (SW-7477, E20)", () => {
  async function saveAs(name) {
    await click(buttonByText(builder(), "Save build"));
    const dialog = document.querySelector(".prompt-builder-builds-dialog");
    await typeInto(dialog.querySelector("input"), name);
    await act(async () => {
      dialog.querySelector("form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle();
  }
  async function openLoadList() {
    await click(buttonByText(builder(), "Load build"));
    await settle();
    return document.querySelector(".prompt-builder-builds-dialog");
  }

  it("AC2: a saved build reloads identically after a restart", async () => {
    await open(IMAGE);
    await makePinnedBuild();
    const before = storedSessions()["advanced-image"];
    await saveAs("Pinned hero");
    expect(document.querySelector(".prompt-builder-builds-dialog")).toBeNull();
    expect(notice()).toContain('Saved "Pinned hero".');
    expect(server.builds).toHaveLength(1);
    expect(server.builds[0].build).toEqual(unstamped(before));

    // Restart: no session, fresh builder state; the saved build exists only on the server, as JSON.
    await close();
    localStorage.clear();
    resetPromptBuilderSessionWritesForTests();
    await open(VIDEO);
    expect(variantPressed()).toBe("Person");
    const dialog = await openLoadList();
    expect(dialog.textContent).toContain("Pinned hero");
    expect(dialog.textContent).toContain("Woman · 1 pick · 2 pinned · 1 edited step");
    await click(byLabel("Load Pinned hero"));
    expect(appConfirm).not.toHaveBeenCalled();
    expect(document.querySelector(".prompt-builder-builds-dialog")).toBeNull();

    // Identical: the build now held (stored as this studio's session) equals the saved one, and the
    // screen shows every part of it. A saved build loads into any target studio.
    await expectPinnedBuildShown();
    expect(unstamped(storedSessions()["advanced-video"])).toEqual(unstamped(before));
    expect(notice()).toContain('Loaded "Pinned hero".');
    // Freshly loaded, the build is not unsaved work.
    await click(buttonByText(builder(), "Exit"));
    expect(appConfirm).not.toHaveBeenCalled();
  });

  it("asks before a load replaces unreturned work, and shows a refused save's reason", async () => {
    await open(IMAGE);
    await makePinnedBuild();
    await saveAs("Pinned hero");
    await click(buttonByText(builder(), "Clear all"));
    await click(tile(catalogView(PROMPT_BUILDER_CATALOG, "woman").steps[0].categories[0].options[1].title));
    const current = stepTextBox(subjectStep.id).value;

    await openLoadList();
    await click(byLabel("Load Pinned hero"));
    expect(appConfirm).toHaveBeenCalledWith(REPLACE_BUILD_CONFIRM);
    expect(stepTextBox(subjectStep.id).value).toBe(current);
    expect(document.querySelector(".prompt-builder-builds-dialog")).not.toBeNull();
    await click(buttonByText(document.querySelector(".prompt-builder-builds-dialog"), "Close"));

    await saveAs("Pinned hero");
    const dialog = document.querySelector(".prompt-builder-builds-dialog");
    expect(dialog.querySelector('[role="alert"]').textContent).toBe(NAME_TAKEN);
  });

  it("Esc closes the save dialog only; Esc on the header buttons still exits the builder", async () => {
    await open(IMAGE);
    await click(buttonByText(builder(), "Save build"));
    const input = document.querySelector(".prompt-builder-builds-dialog input");
    expect(document.activeElement).toBe(input);
    await act(async () => {
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(document.querySelector(".prompt-builder-builds-dialog")).toBeNull();
    expect(onClose).not.toHaveBeenCalled();

    await act(async () => {
      buttonByText(builder(), "Load build").dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("refuses to load a saved build this version cannot read", async () => {
    server.builds.push({ id: "future", name: "Future", scope: "global", build: { version: 2 } });
    await open(IMAGE);
    const dialog = await openLoadList();
    await click(byLabel("Load Future"));
    expect(dialog.querySelector('[role="alert"]').textContent).toContain('"Future" could not be loaded. The saved build uses format version 2');
    expect(variantPressed()).toBe("Person");
  });
});
