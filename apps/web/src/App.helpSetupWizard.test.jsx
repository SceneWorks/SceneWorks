// SW-7491 — Help opened from the desktop setup wizard: the wizard stays mounted (hidden) under
// Help, so its step and typed project name survive Help -> Back; and a launch never restores
// Help ahead of the wizard.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const { invoke } = vi.hoisted(() => ({ invoke: vi.fn() }));
vi.mock("./runtime.js", () => ({
  isDesktop: true,
  tauriInvoke: invoke,
}));

import { App } from "./main.jsx";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";

let root, container, storedPreferences;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  storedPreferences = { simpleUi: false };
  window.localStorage.clear();
  window.innerWidth = 1440;
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  invoke.mockImplementation((command) => Promise.resolve(
    command === "get_storage_setup" ? { setupCompleted: false } : null,
  ));
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok", authRequired: false });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([]);
    if (path.endsWith("/ui-preferences")) return response(storedPreferences);
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    return response([]);
  }));
});
// Opening Help writes `#help/...` to the address (SW-7492); start each test without it.
afterEach(async () => { await unmountRoot(root, container); window.history.replaceState(null, "", "/"); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const helpIcon = () => container.querySelector(".topbar .topbar-help");
const wizard = () => container.querySelector(".setup-wizard");
const buttonByText = (text) => [...container.querySelectorAll("button")].find((button) => button.textContent.trim() === text);

async function renderApp() {
  await act(async () => root.render(<App />));
  await settle();
  await settle();
}

it("keeps the wizard's step and typed project name across Help and Back", async () => {
  await renderApp();
  expect(wizard()).not.toBeNull();
  await click(buttonByText("Continue"));
  const input = container.querySelector('input[aria-label="Project name"]');
  await act(async () => {
    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(input, "Short film");
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
  });

  expect(helpIcon().getAttribute("aria-label")).toBe("Help for Setup wizard");
  await click(helpIcon());
  expect(container.querySelector(".help-topic-title").textContent).toBe("Setup wizard");
  expect(wizard().closest(".first-run-host").hidden).toBe(true);

  await click(container.querySelector(".help-back"));
  expect(container.querySelector(".help-screen")).toBeNull();
  expect(wizard().closest(".first-run-host").hidden).toBe(false);
  // Still on the project step, with the name the user typed.
  expect(container.querySelector('input[aria-label="Project name"]')).toBe(input);
  expect(input.value).toBe("Short film");
});

it("opens a topic from a wizard link, with Back returning to the wizard step (SW-7498)", async () => {
  await renderApp();
  await click(buttonByText("Continue"));
  const link = [...wizard().querySelectorAll("a.help-link")].find((item) => item.textContent === "What a project holds");
  await click(link);
  expect(container.querySelector(".help-topic-title").textContent).toBe("Workspaces");
  expect(container.querySelector(".help-back").textContent).toContain("Back to Setup wizard");

  await click(container.querySelector(".help-back"));
  expect(container.querySelector(".help-screen")).toBeNull();
  expect(wizard().closest(".first-run-host").hidden).toBe(false);
  expect(container.querySelector('input[aria-label="Project name"]')).not.toBeNull();
});

it("shows the wizard, not Help, when the stored page is Help", async () => {
  storedPreferences = { simpleUi: false, activeView: "Help" };
  await renderApp();
  expect(container.querySelector(".help-screen")).toBeNull();
  expect(wizard()).not.toBeNull();
  expect(wizard().closest(".first-run-host").hidden).toBe(false);
});
