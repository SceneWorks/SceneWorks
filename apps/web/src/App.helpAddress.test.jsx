// SW-7492 — Help at the app level: the address bar (`#help/<topic>/<anchor>`, E11), search
// results opening their section (E8), and `app:` links through the page leave guard (E9).

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { appConfirm } from "./appConfirm.jsx";
import { viewTitles } from "./components/shell/ShellChrome.jsx";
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
afterEach(async () => {
  await unmountRoot(root, container);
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

// The shell swap a narrowing window makes while Help is open. A Simple shell that has just mounted
// lays out in its desktop band (a 244px sidebar beside the content) until its first width
// measurement arrives, then reflows to the phone band. A body that lands in between was scrolled
// in the first layout; the Help screen must scroll again once the shell settles, and stop doing so
// once the user scrolls. Geometry follows the shell's band (`data-bp`): the heading sits 4600px
// into `.su-body` beside the sidebar and 1400px into it full width. Layout changes reach every
// ResizeObserver here only when the test delivers them, as a browser does a frame later.
it("scrolls to the section in the settled Simple layout after a swap from Advanced", async () => {
  const style = document.head.appendChild(document.createElement("style"));
  style.textContent = ".workspace, .su-body { overflow-y: auto; } .topbar { position: sticky; }";
  const observers = new Set();
  vi.stubGlobal("ResizeObserver", class {
    constructor(callback) { this.callback = callback; this.targets = new Set(); }
    observe(target) { this.targets.add(target); observers.add(this); }
    disconnect() { observers.delete(this); }
  });
  const width = () => window.innerWidth;
  // Two frames: the shell hears its new width and reflows, which resizes the Help screen, whose
  // observer hears about it in the next frame.
  const layout = async () => {
    for (let frame = 0; frame < 2; frame += 1) {
      await act(async () => {
        for (const observer of [...observers]) {
          const entries = [...observer.targets].map((target) => ({ target, contentRect: { width: width() } }));
          if (entries.length) observer.callback(entries);
        }
      });
    }
  };
  const scrollTops = new WeakMap();
  const scrollTop = Object.getOwnPropertyDescriptor(Element.prototype, "scrollTop");
  Object.defineProperty(Element.prototype, "scrollTop", {
    configurable: true,
    get() { return scrollTops.get(this) ?? 0; },
    set(value) { scrollTops.set(this, value); },
  });
  // `.su-body` is 748px tall over 7000px of content: it scrolls to 6252 at most.
  const extents = ["scrollHeight", "clientHeight"].map((name) => [name, Object.getOwnPropertyDescriptor(Element.prototype, name)]);
  for (const [name, value] of [["scrollHeight", 7000], ["clientHeight", 748]]) {
    Object.defineProperty(Element.prototype, name, { configurable: true, get() { return this.matches(".su-body") ? value : 0; } });
  }
  const scroller = () => container.querySelector(".su-body") ?? container.querySelector(".workspace");
  // The observers holding the Help view (the shell's own observer watches its root instead).
  const holds = () => [...observers].filter((observer) => [...observer.targets].some((target) => target.classList.contains("help-screen")));
  const box = (top, height) => ({ top, height, bottom: top + height, left: 0, right: width(), width: width(), x: 0, y: top, toJSON() {} });
  const sectionAt = () => (container.querySelector(".su-root")?.dataset.bp === "phone" ? 1400 : 4600);
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function rect() {
    const scrolled = scroller()?.scrollTop ?? 0;
    if (this.matches(".su-body")) return box(64, 812 - 64);
    if (this.classList.contains("help-screen")) return box(64 + 80 - scrolled, 6000);
    if (this.id === "help-clear-completed") return box(64 + sectionAt() - scrolled, 30);
    return box(0, 0);
  });
  try {
    await renderApp("/#help/simple-and-advanced-ui");
    expect(container.querySelector(".su-root")).toBeNull();

    // The window narrows to a phone: App swaps to the Simple shell, which keeps Help open.
    window.innerWidth = 375;
    await act(async () => window.dispatchEvent(new window.Event("resize")));
    await settle();
    await settle();
    expect(container.querySelector(".su-root").dataset.bp).toBe("desktop");

    // An address arrives before the shell has measured itself.
    await act(async () => {
      window.history.pushState(null, "", "/#help/queue/clear-completed");
      window.dispatchEvent(new window.PopStateEvent("popstate"));
    });
    await settle();
    expect(document.activeElement.id).toBe("help-clear-completed");
    expect(scroller().scrollTop).toBe(4600 - 12);

    // The shell measures 375px and reflows to the phone band: the heading is 12px below the
    // top of `.su-body` again.
    await layout();
    expect(container.querySelector(".su-root").dataset.bp).toBe("phone");
    expect(scroller().scrollTop).toBe(1400 - 12);

    // Once the user scrolls, by any means, a later layout change leaves their position alone.
    // Each round opens the section again, which replaces the hold: the last one is disconnected.
    const userScrolls = {
      wheel: () => scroller().dispatchEvent(new window.WheelEvent("wheel", { bubbles: true })),
      keydown: () => document.activeElement.dispatchEvent(new window.KeyboardEvent("keydown", { bubbles: true, key: "PageDown" })),
      pointerdown: () => scroller().dispatchEvent(new window.Event("pointerdown", { bubbles: true })),
      // A dragged scrollbar thumb, say: no input event reaches the scroller, only its scrolling.
      scroll: () => {
        scroller().scrollTop = 900;
        scroller().dispatchEvent(new window.Event("scroll"));
      },
    };
    let previous = null;
    for (const [kind, scrollByUser] of Object.entries(userScrolls)) {
      await act(async () => {
        window.history.pushState(null, "", "/#help/queue/clear-completed");
        window.dispatchEvent(new window.PopStateEvent("popstate"));
      });
      await settle();
      expect(holds(), kind).toHaveLength(1);
      expect(holds()[0], kind).not.toBe(previous);
      [previous] = holds();
      expect(scroller().scrollTop, kind).toBe(1400 - 12);

      if (kind === "scroll") {
        // The hold's own scroll, and a reflow clamping it at the bottom, do not release it.
        scroller().dispatchEvent(new window.Event("scroll"));
        scroller().scrollTop = 7000 - 748;
        scroller().dispatchEvent(new window.Event("scroll"));
        expect(holds()).toHaveLength(1);
        await layout();
        expect(scroller().scrollTop).toBe(1400 - 12);
      }

      scrollByUser();
      scroller().scrollTop = 900;
      expect(holds(), kind).toHaveLength(0);
      window.innerWidth = window.innerWidth === 375 ? 380 : 375;
      await layout();
      expect(scroller().scrollTop, kind).toBe(900);
    }
  } finally {
    Object.defineProperty(Element.prototype, "scrollTop", scrollTop);
    for (const [name, descriptor] of extents) {
      if (descriptor) Object.defineProperty(Element.prototype, name, descriptor);
      else delete Element.prototype[name];
    }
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

// Codex review on PR #3661: a width change swaps the shell, which remounts the Help screen with
// Help still open. History stays as it was, so Back returns to the previous topic, not out of Help.
it.each([
  ["desktop to phone", 1440, 375, null, ".su-root"],
  ["phone to desktop", 375, 1440, ".su-root", null],
])("keeps Help's topic history across a shell swap from %s", async (_name, before, after, shellBefore, shellAfter) => {
  window.innerWidth = before;
  await renderApp("/#help/getting-started");
  const shell = (selector) => (selector ? container.querySelector(selector) !== null : container.querySelector(".su-root") === null);
  expect(shell(shellBefore)).toBe(true);
  expect(topicTitle()).toBe("Getting started");
  await click(treeItem("Queue"));
  expect(topicTitle()).toBe("Queue");
  expect(window.location.hash).toBe("#help/queue");

  window.innerWidth = after;
  await act(async () => window.dispatchEvent(new window.Event("resize")));
  await settle();
  await settle();
  expect(shell(shellAfter)).toBe(true);
  expect(topicTitle()).toBe("Queue");
  expect(window.location.hash).toBe("#help/queue");

  await travel(-1);
  expect(topicTitle()).toBe("Getting started");
  expect(window.location.hash).toBe("#help/getting-started");
  await travel(1);
  expect(topicTitle()).toBe("Queue");
  expect(window.location.hash).toBe("#help/queue");
  expect(shell(shellAfter)).toBe(true);
});

// E15: Help opened from a page's help icon stays open when the window crosses the phone width,
// at the same topic, with no history entry added. Back/Forward still move between topics, and
// "Back to ..." returns to the page Help was opened from in the shell now on screen, or to that
// shell's home when it has no such page.
it.each([
  ["desktop to phone", "Queue", 1440, 375, "Queue", "Queue"],
  ["desktop to phone", "Logs", 1440, 375, "Image Studio", "Image Studio"],
  ["phone to desktop", "Audio", 375, 1440, viewTitles.Audio.title, viewTitles.Audio.title],
  ["phone to desktop", "Model Manager", 375, 1440, viewTitles.Models.title, viewTitles.Models.title],
])("keeps Help opened by the help icon across a shell swap from %s (opened on %s)", async (_name, page, before, after, backLabel, landsOn) => {
  window.innerWidth = before;
  await renderApp();
  const simpleBefore = before < after;
  expect(container.querySelector(".su-root") !== null).toBe(simpleBefore);
  if (simpleBefore) {
    await click([...container.querySelectorAll(".su-nav-item")].find((button) => button.textContent.trim() === page));
  } else {
    await click(navItem(page));
  }
  await settle();
  await click(container.querySelector(simpleBefore ? ".su-topbar-help" : ".topbar .topbar-help"));
  await settle();
  const firstTopic = topicTitle();
  const firstAddress = window.location.hash;
  expect(firstAddress).toMatch(/^#help\//);
  await click(treeItem(firstTopic === "Getting started" ? "Queue" : "Getting started"));
  const secondTopic = topicTitle();
  const secondAddress = window.location.hash;
  expect(secondAddress).not.toBe(firstAddress);
  const entries = window.history.length;

  window.innerWidth = after;
  await act(async () => window.dispatchEvent(new window.Event("resize")));
  await settle();
  await settle();
  expect(container.querySelector(".su-root") !== null).toBe(!simpleBefore);
  expect(topicTitle()).toBe(secondTopic);
  expect(window.location.hash).toBe(secondAddress);
  expect(window.history.length).toBe(entries);
  expect(container.querySelector(".help-back").textContent).toBe(`Back to ${backLabel}`);

  await travel(-1);
  expect(topicTitle()).toBe(firstTopic);
  expect(window.location.hash).toBe(firstAddress);
  await travel(1);
  expect(topicTitle()).toBe(secondTopic);
  expect(window.location.hash).toBe(secondAddress);

  await click(container.querySelector(".help-back"));
  await settle();
  expect(topicTitle()).toBeNull();
  expect(window.location.hash).toBe("");
  expect(simpleBefore ? topbarTitle() : container.querySelector(".su-topbar-title strong").textContent).toBe(landsOn);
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
