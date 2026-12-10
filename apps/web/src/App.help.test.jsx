// SW-7491 — in-app help in the Advanced shell: the sidebar Help item sits below Settings and
// opens Help home; the top-bar help icon opens the current page's topic; "Back to <page>"
// returns to it. Leave-guard coverage for the icon lives in App.pageExitGuards.test.jsx.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";

let root, container, projects, storedPreferences, preferenceWrites;
beforeEach(() => {
  projects = [{ id: "project", name: "Project" }];
  storedPreferences = { simpleUi: false };
  preferenceWrites = [];
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  window.innerWidth = 1440;
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  vi.stubGlobal("fetch", vi.fn(async (url, options = {}) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response(projects);
    if (path.endsWith("/ui-preferences")) {
      if (options.method && options.method !== "GET") preferenceWrites.push(JSON.parse(options.body));
      return response(storedPreferences);
    }
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    return response([]);
  }));
});
// Opening Help writes `#help/...` to the address (SW-7492); start each test without it.
afterEach(async () => { await unmountRoot(root, container); window.history.replaceState(null, "", "/"); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const navItem = (label) => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label);
const topbarTitle = () => container.querySelector(".topbar-title h1").textContent;
const helpIcon = () => container.querySelector(".topbar .topbar-help");
const buttonByText = (text) => [...container.querySelectorAll("button")].find((button) => button.textContent.trim() === text);

async function renderApp() {
  await act(async () => root.render(<App />));
  await settle();
}

it("lists Help directly below Settings and above Licenses in the System section", async () => {
  await renderApp();
  const system = [...container.querySelectorAll(".sidebar-section")].find((section) => section.querySelector(".sidebar-section-title").textContent === "System");
  expect([...system.querySelectorAll(".nav-item")].map((button) => button.textContent)).toEqual(["Queue", "Stats", "Logs", "Settings", "Help", "Licenses"]);
});

it("opens Help home from the sidebar, with the topic tree and Getting started", async () => {
  await renderApp();
  await click(navItem("Help"));
  expect(topbarTitle()).toBe("Help");
  expect(container.querySelector(".topbar-title p").textContent).toBe("How each page, concept and control in SceneWorks works.");
  expect(container.querySelector(".help-home h2").textContent).toBe("Help topics");
  expect([...container.querySelectorAll(".help-tree-group h3")].map((heading) => heading.textContent)).toEqual(["Getting started", "Concepts", "Pages", "Reference"]);
  expect(container.querySelector(".help-start .help-start-label").textContent).toBe("Getting started");
  expect(container.querySelector("[data-help-search-slot]")).not.toBeNull();
  expect(container.querySelector(".help-back")).toBeNull();
});

it("opens the current page's topic from the top-bar icon and goes back to the page", async () => {
  await renderApp();
  await click(navItem("Logs"));
  expect(helpIcon().getAttribute("aria-label")).toBe("Help for Logs");
  expect(helpIcon().getAttribute("title")).toBe("Help for Logs");
  await click(helpIcon());
  expect(topbarTitle()).toBe("Help");
  expect(navItem("Help").getAttribute("aria-current")).toBe("page");
  const title = container.querySelector(".help-topic-title");
  expect(title.textContent).toBe("Logs");
  expect(document.activeElement).toBe(title);
  expect(container.querySelector(".help-topic .markdown-body h2[id^='help-']")).not.toBeNull();
  expect(container.querySelector('.help-tree-item[aria-current="page"]').textContent).toBe("Logs");

  // In-topic navigation keeps the way back.
  await click(buttonByText("Getting started"));
  expect(container.querySelector(".help-topic-title").textContent).toBe("Getting started");
  await click(container.querySelector(".help-back"));
  expect(container.querySelector(".help-back")).toBeNull();
  expect(topbarTitle()).toBe("Logs");
  expect(navItem("Logs").getAttribute("aria-current")).toBe("page");
});

it("shows Help home when Help is chosen in the sidebar while a topic is open", async () => {
  await renderApp();
  await click(navItem("Queue"));
  await click(helpIcon());
  expect(container.querySelector(".help-topic-title").textContent).toBe("Queue");
  await click(navItem("Help"));
  expect(container.querySelector(".help-topic")).toBeNull();
  expect(container.querySelector(".help-home h2").textContent).toBe("Help topics");
  expect(container.querySelector(".help-back")).toBeNull();
});

it("follows help: links inside a topic and opens the Help topic from the icon on Help", async () => {
  await renderApp();
  await click(navItem("Help"));
  await click(helpIcon());
  expect(helpIcon().getAttribute("aria-label")).toBe("Help for Help");
  expect(container.querySelector(".help-topic-title").textContent).toBe("Help");
  const links = () => [...container.querySelectorAll(".help-topic .markdown-body a")];

  // A section link inside the topic moves focus to that heading, without leaving the page.
  const sectionLink = links().find((anchor) => anchor.textContent === "Back to the page");
  expect(sectionLink.getAttribute("href")).toBe("#help/help/back-to-the-page");
  expect(sectionLink.getAttribute("target")).toBeNull();
  await click(sectionLink);
  expect(document.activeElement).toBe(container.querySelector("#help-back-to-the-page"));
  expect(document.activeElement.textContent).toBe("Back to the page");

  // A link to another topic opens it in place.
  const topicLink = links().find((anchor) => anchor.textContent === "Getting started");
  expect(topicLink.getAttribute("href")).toBe("#help/getting-started");
  await click(topicLink);
  expect(container.querySelector(".help-topic-title").textContent).toBe("Getting started");
  expect(container.querySelector('.help-tree-item[aria-current="page"]').textContent).toBe("Getting started");

  // Related topics open in place, too.
  const related = container.querySelector(".help-related a");
  expect(related.getAttribute("href")).toMatch(/^#help\//);
  const relatedTitle = related.textContent;
  await click(related);
  expect(container.querySelector(".help-topic-title").textContent).toBe(relatedTitle);
});

it("keeps the first-workspace screen's typed name across Help and Back", async () => {
  projects = [];
  await renderApp();
  // The first-workspace screen loads lazily once the empty project list arrives.
  await settle();
  const nameInput = () => container.querySelector('input[aria-label="Workspace name"]');
  const input = nameInput();
  await act(async () => {
    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(input, "My film");
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
  });
  expect(helpIcon().getAttribute("aria-label")).toBe("Help for Create your first workspace");
  await click(helpIcon());
  expect(container.querySelector(".help-topic-title").textContent).toBe("Create your first workspace");
  // The gate stays mounted, hidden, while Help is open.
  expect(container.querySelector(".first-run-host").hidden).toBe(true);
  expect(nameInput()).toBe(input);
  await click(container.querySelector(".help-back"));
  expect(container.querySelector(".first-run-host").hidden).toBe(false);
  expect(nameInput()).toBe(input);
  expect(nameInput().value).toBe("My film");
});

it("opens the workspaces topic from the first-workspace screen's link (SW-7498)", async () => {
  projects = [];
  await renderApp();
  const link = container.querySelector('.first-run-gate a[href^="#help"]');
  expect(link.getAttribute("href")).toBe("#help/workspaces");
  await click(link);
  await settle();
  expect(container.querySelector(".help-topic-title").textContent).toBe("Workspaces");
  expect(container.querySelector(".first-run-host").hidden).toBe(true);
  expect(container.querySelector(".help-back").textContent).toContain("Back to Create your first workspace");

  await click(container.querySelector(".help-back"));
  expect(container.querySelector(".help-screen")).toBeNull();
  expect(container.querySelector(".first-run-host").hidden).toBe(false);
  expect(container.querySelector(".first-run-gate")).not.toBeNull();
});

it("never persists Help as the page to reopen, and ignores a stored Help", async () => {
  storedPreferences = { simpleUi: false, activeView: "Help" };
  await renderApp();
  // A stored "Help" (from before this rule) is not restored: the default page opens instead.
  expect(topbarTitle()).toBe("Assets");
  await click(navItem("Logs"));
  await click(helpIcon());
  await click(navItem("Help"));
  await settle();
  const views = preferenceWrites.map((write) => write.activeView).filter(Boolean);
  expect(views).toContain("Logs");
  expect(views).not.toContain("Help");
  expect(views.at(-1)).toBe("Logs");
});
