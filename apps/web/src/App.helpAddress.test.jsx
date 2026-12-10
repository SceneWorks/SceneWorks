// SW-7492 — Help at the app level: the address bar (`#help/<topic>/<anchor>`, E11), search
// results opening their section (E8), and `app:` links through the page leave guard (E9).

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { appConfirm } from "./appConfirm.jsx";
import { useAppStaticOptional } from "./context/AppContext.js";
import { usePageLeaveGuard } from "./hooks/usePageLeaveGuard.js";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, setInput, unmountRoot } from "./testUtils/dom.js";

// A leave guard that stays registered while Help is open (the sidebar logo is always mounted),
// so following an `app:` link from Help has a guard to pass. Armed per test. The logo also
// renders outside the app providers (the access gate), where it registers nothing.
const guard = { armed: false };
function LeaveGuard() {
  usePageLeaveGuard(() => (guard.armed ? appConfirm({ title: "Leave?", message: "Discard unsaved work?" }) : true));
  return null;
}
vi.mock("./components/Logo.jsx", () => ({
  Logo: function GuardedLogo() {
    return useAppStaticOptional() ? <LeaveGuard /> : null;
  },
}));

let root, container, prefs;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  window.innerWidth = 1440;
  guard.armed = false;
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
    return response([]);
  }));
});
afterEach(() => {
  unmountRoot(root, container);
  window.history.replaceState(null, "", "/");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const navItem = (label) => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label);
const topbarTitle = () => container.querySelector(".topbar-title h1")?.textContent;
const topicTitle = () => container.querySelector(".help-topic-title")?.textContent ?? null;
const treeItem = (label) => [...container.querySelectorAll(".help-tree-item")].find((button) => button.textContent.startsWith(label));
const topicLink = (text) => [...container.querySelectorAll(".help-topic .markdown-body a")].find((anchor) => anchor.textContent === text);

async function renderApp(address = "/") {
  window.history.replaceState(null, "", address);
  await act(async () => root.render(<App />));
  await settle();
  // The Simple shell mounts after the preferences land, and loads Help after that.
  await settle();
}

// A link click as a user makes it: cancelable, so the handler's preventDefault keeps the
// browser from following the href.
async function follow(link) {
  await act(async () => {
    link.dispatchEvent(new window.MouseEvent("click", { bubbles: true, cancelable: true }));
  });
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

it("opens the topic and section named by the address at load, over the remembered page", async () => {
  prefs = { simpleUi: false, activeView: "Image" };
  await renderApp("/#help/queue/job-cards");
  expect(topbarTitle()).toBe("Help");
  expect(topicTitle()).toBe("Queue");
  expect(document.activeElement.id).toBe("help-job-cards");
  expect(window.location.hash).toBe("#help/queue/job-cards");
});

// jsdom has no layout: give each shell's scroller, what is pinned in it, the Help screen and one
// heading the geometry they have at 1440x900, moving with the scroller's scrollTop.
//   Advanced: `.workspace` scrolls and holds the sticky `.topbar` (63.5px tall).
//   Simple:   `.su-body` scrolls below `.su-topbar`, which sits outside it: nothing is pinned.
it.each([
  ["Advanced", { simpleUi: false }, ".workspace", 0, 63.5],
  ["Simple", { simpleUi: true }, ".su-body", 64, 0],
])("scrolls an opened section or topic to just below what is pinned (%s)", async (_shell, shellPrefs, scrollerSelector, scrollerTop, pinned) => {
  prefs = shellPrefs;
  const style = document.head.appendChild(document.createElement("style"));
  style.textContent = ".workspace, .su-body { overflow-y: auto; } .topbar { position: sticky; }";
  const scrollTops = new WeakMap();
  const scrollTop = Object.getOwnPropertyDescriptor(Element.prototype, "scrollTop");
  Object.defineProperty(Element.prototype, "scrollTop", {
    configurable: true,
    get() { return scrollTops.get(this) ?? 0; },
    set(value) { scrollTops.set(this, value); },
  });
  const scroller = () => container.querySelector(scrollerSelector);
  const box = (top, height) => ({ top, height, bottom: top + height, left: 0, right: 1440, width: 1440, x: 0, y: top, toJSON() {} });
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function rect() {
    const scrolled = scroller()?.scrollTop ?? 0;
    if (this.matches(scrollerSelector)) return box(scrollerTop, 900 - scrollerTop);
    if (this.classList.contains("topbar")) return box(0, 63.5);
    if (this.classList.contains("help-screen")) return box(scrollerTop + 80 - scrolled, 3000);
    if (this.id === "help-job-cards") return box(scrollerTop + 1400 - scrolled, 30);
    return box(0, 0);
  });
  try {
    // A section: its heading lands 12px below the top bar's bottom edge, not under it.
    await renderApp("/#help/queue/job-cards");
    expect(container.querySelector(".su-root") !== null).toBe(shellPrefs.simpleUi);
    expect(document.activeElement.id).toBe("help-job-cards");
    expect(scroller().scrollTop).toBe(1400 - pinned - 12);
    // The topic rail sticks below the same pinned edge (help.css `top: var(--help-pinned-top)`).
    expect(container.querySelector(".help-screen").style.getPropertyValue("--help-pinned-top")).toBe(`${pinned}px`);

    // A topic: the top of Help (search, Back, title) shows below the top bar.
    await click(container.querySelector(".help-tree-item"));
    expect(document.activeElement.classList.contains("help-topic-title")).toBe(true);
    expect(scroller().scrollTop).toBe(Math.max(0, 80 - pinned - 12));
  } finally {
    Object.defineProperty(Element.prototype, "scrollTop", scrollTop);
    style.remove();
  }
});

it("opens the address in the Simple UI too", async () => {
  prefs = { simpleUi: true };
  await renderApp("/#help/help/simple-ui");
  expect(container.querySelector(".su-root")).not.toBeNull();
  expect(topicTitle()).toBe("Help");
  expect(document.activeElement.id).toBe("help-simple-ui");
  expect(window.location.hash).toBe("#help/help/simple-ui");
});

it("replaces an address that names a missing topic with Help home", async () => {
  await renderApp("/#help/no-such-topic/nowhere");
  expect(container.querySelector(".help-home")).not.toBeNull();
  expect(window.location.hash).toBe("#help");
});

it("opens a search result at its section, tracks topics in history and clears the address on leaving", async () => {
  await renderApp();
  expect(window.location.hash).toBe("");
  await click(navItem("Help"));
  expect(window.location.hash).toBe("#help");

  // Search from Help home: the first result opens its topic at its section, with focus there.
  const box = container.querySelector('.help-search [role="combobox"]');
  // The search corpus and the chosen topic's body load on demand (SW-F404): settle each.
  await act(async () => { box.focus(); setInput(box, "back to the page"); });
  await settle();
  const first = container.querySelector('[role="option"]');
  const resultTopic = first.querySelector(".help-search-result-title").firstChild.textContent;
  const resultSection = first.querySelector(".help-search-result-section").textContent;
  await act(async () => box.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true })));
  await settle();
  expect(topicTitle()).toBe(resultTopic);
  expect(document.activeElement.textContent).toBe(resultSection);
  const sectionAddress = window.location.hash;
  expect(sectionAddress).toMatch(new RegExp(`^#help/[a-z0-9-]+/${document.activeElement.id.replace(/^help-/, "")}$`));

  // Search stays available in a topic; a second topic pushes a history entry.
  expect(container.querySelector('.help-topic-title') && container.querySelector('.help-search [role="combobox"]')).not.toBeNull();
  await click(treeItem("Getting started"));
  expect(window.location.hash).toBe("#help/getting-started");

  await travel(-1);
  expect(topicTitle()).toBe(resultTopic);
  expect(document.activeElement.textContent).toBe(resultSection);
  await travel(1);
  expect(topicTitle()).toBe("Getting started");

  // Back past Help home returns to the page shown before Help; forward reopens Help.
  await travel(-2);
  expect(container.querySelector(".help-home")).not.toBeNull();
  await travel(-1);
  expect(window.location.hash).toBe("");
  expect(topbarTitle()).toBe("Assets");
  await travel(1);
  expect(topbarTitle()).toBe("Help");
  expect(container.querySelector(".help-home")).not.toBeNull();

  // Leaving Help clears the address; no other page writes one.
  await click(navItem("Logs"));
  expect(topbarTitle()).toBe("Logs");
  expect(window.location.hash).toBe("");
  expect(window.location.href.endsWith("/")).toBe(true);
  await click(navItem("Queue"));
  expect(window.location.hash).toBe("");
});

it("follows an app: link through the page leave guard", async () => {
  await renderApp("/#help/help");
  const link = topicLink("Settings");
  expect(link.getAttribute("target")).toBeNull();
  guard.armed = true;

  await follow(link);
  expect(document.querySelector(".app-confirm-modal")).not.toBeNull();
  await click([...document.querySelectorAll(".app-confirm-modal button")].find((button) => button.textContent === "Cancel"));
  expect(topbarTitle()).toBe("Help");
  expect(topicTitle()).toBe("Help");
  expect(window.location.hash).toBe("#help/help");

  await follow(topicLink("Settings"));
  await click(document.querySelector(".app-confirm-modal .primary-action"));
  expect(topbarTitle()).toBe("Settings");
  expect(window.location.hash).toBe("");
});

it("returns to the last topic read when Back follows leaving Help for a page", async () => {
  await renderApp();
  await click(navItem("Help"));
  await click(treeItem("Getting started"));
  await click(treeItem("Queue"));
  expect(window.location.hash).toBe("#help/queue");
  await click(navItem("Logs"));
  expect(topbarTitle()).toBe("Logs");
  expect(window.location.hash).toBe("");

  await travel(-1);
  expect(topbarTitle()).toBe("Help");
  expect(topicTitle()).toBe("Queue");
  expect(window.location.hash).toBe("#help/queue");
  await travel(-1);
  expect(topicTitle()).toBe("Getting started");
  await travel(2);
  expect(topbarTitle()).toBe("Logs");
  expect(window.location.hash).toBe("");
});

it("asks the page leave guard before back/forward reopens Help, and drops the address on cancel", async () => {
  await renderApp();
  await click(navItem("Help"));
  await click(treeItem("Getting started"));
  await click(navItem("Logs"));
  expect(window.location.hash).toBe("");
  guard.armed = true;

  await travel(-1);
  // Back lands on the last topic's own entry.
  expect(window.location.hash).toBe("#help/getting-started");
  expect(document.querySelector(".app-confirm-modal")).not.toBeNull();
  await click([...document.querySelectorAll(".app-confirm-modal button")].find((button) => button.textContent === "Cancel"));
  expect(topbarTitle()).toBe("Logs");
  expect(window.location.hash).toBe("");
});

it("opens the matching Simple screen from an app: link in the Simple UI", async () => {
  prefs = { simpleUi: true };
  await renderApp("/#help/help");
  expect(container.querySelector(".su-root")).not.toBeNull();
  await follow(topicLink("Settings"));
  expect(container.querySelector(".su-topbar-title strong").textContent).toBe("Settings");
  expect(container.querySelector(".su-root")).not.toBeNull();
  expect(window.location.hash).toBe("");
});
