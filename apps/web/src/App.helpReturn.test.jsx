// E4 — Back from Help returns to the page and the sub-view it was opened from. Help replaces the
// page, so the page remounts on the way back and reads its tab or mode from the sub-views it
// reported (useRestoredSubView); "Back to …" and the browser's Back do the same.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";

let root, container, prefs;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  window.innerWidth = 1440;
  prefs = { simpleUi: false };
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project", name: "Project" }]);
    if (path.endsWith("/ui-preferences")) return response(prefs);
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/models")) {
      return response([{ id: "krea_2_turbo", name: "Krea", type: "image", family: "krea2", capabilities: ["text_to_image", "edit_image"], ui: { editReferences: {} } }]);
    }
    return response([]);
  }));
});
afterEach(async () => {
  await unmountRoot(root, container);
  window.history.replaceState(null, "", "/");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const navItem = (label) => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label);
const simpleNavItem = (label) => [...container.querySelectorAll(".su-nav-item")].find((button) => button.textContent.includes(label));
const topbarTitle = () => container.querySelector(".topbar-title h1")?.textContent;
const tab = (list, label) => [...container.querySelectorAll(`${list} [role="tab"]`)].find((button) => button.textContent.trim() === label);
const selectedTab = (list) => container.querySelector(`${list} [role="tab"][aria-selected="true"]`)?.textContent.trim();
const back = () => container.querySelector(".help-back");
const settingsTabs = '[aria-label="Settings section"]';
const imageModes = '[aria-label="Image mode"]';

async function renderApp() {
  await act(async () => root.render(<App />));
  await settle();
  await settle();
}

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

it.each([
  ["Back to Settings", async () => { expect(back().textContent).toBe("Back to Settings"); await click(back()); }],
  ["the browser's Back", () => travel(-1)],
])("returns to the Settings tab Help was opened from (%s)", async (_way, goBack) => {
  await renderApp();
  await click(navItem("Settings"));
  await click(tab(settingsTabs, "Device"));
  await click(container.querySelector(".topbar .topbar-help"));
  expect(topbarTitle()).toBe("Help");

  await goBack();
  expect(topbarTitle()).toBe("Settings");
  expect(selectedTab(settingsTabs)).toBe("Device");

  // Only the way back restores: a later visit starts on the first tab.
  await click(navItem("Queue"));
  await click(navItem("Settings"));
  expect(selectedTab(settingsTabs)).toBe("Appearance");
});

it("returns to the Image Studio mode Help was opened from", async () => {
  await renderApp();
  await click(navItem("Image"));
  await click(tab(imageModes, "Edit"));
  expect(selectedTab(imageModes)).toBe("Edit");
  await click(container.querySelector(".topbar .topbar-help"));
  expect(topbarTitle()).toBe("Help");

  await click(back());
  expect(topbarTitle()).toBe("Image Studio");
  expect(selectedTab(imageModes)).toBe("Edit");
});

it("returns to the Simple Model Manager tab Help was opened from, by either way back", async () => {
  prefs = { simpleUi: true };
  await renderApp();
  const title = () => container.querySelector(".su-topbar-title strong").textContent;
  const openHelp = () => click(container.querySelector('[aria-label="Help for Model Manager"]'));

  await click(simpleNavItem("Model Manager"));
  await click(tab(".su-tabs", "Video"));
  await openHelp();
  expect(title()).toBe("Help");
  expect(back().textContent).toBe("Back to Model Manager");
  await click(back());
  expect(title()).toBe("Model Manager");
  expect(selectedTab(".su-tabs")).toBe("Video");

  await click(tab(".su-tabs", "LoRAs"));
  await openHelp();
  await travel(-1);
  expect(title()).toBe("Model Manager");
  expect(selectedTab(".su-tabs")).toBe("LoRAs");

  await click(simpleNavItem("Queue"));
  await click(simpleNavItem("Model Manager"));
  expect(selectedTab(".su-tabs")).toBe("Image");
});
