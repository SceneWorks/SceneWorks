// SW-7493 — help links and sub-views in the Advanced shell: a HelpLink and an InfoTip
// "Learn more" on a page open their topic section with that page as the way back, and the
// top-bar help icon opens the section mapped to the sub-view the page reports (Settings tabs).
// Leave-guard coverage for HelpLink lives in App.pageExitGuards.test.jsx.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { InfoTip } from "./components/InfoTip.jsx";
import { Modal } from "./components/Modal.jsx";
import { HelpLink } from "./help/HelpLink.jsx";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";

// Logs stands in for any page that links to help or opens a dialog.
vi.mock("./screens/LogsScreen.jsx", () => ({
  LogsScreen: function LogsScreen() {
    const [dialog, setDialog] = React.useState(false);
    return (
      <section data-logs-page="">
        <HelpLink anchor="device" topic="settings">Device settings help</HelpLink>
        <InfoTip help="settings#server">Remote access note.</InfoTip>
        <button data-open-dialog="" onClick={() => setDialog(true)} type="button">Open dialog</button>
        {dialog ? <Modal label="Logs dialog" onClose={() => setDialog(false)}><p>Dialog body</p></Modal> : null}
      </section>
    );
  },
}));

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  window.innerWidth = 1440;
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project", name: "Project" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi: false });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    return response([]);
  }));
});
afterEach(async () => { await unmountRoot(root, container); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const navItem = (label) => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label);
const topbarTitle = () => container.querySelector(".topbar-title h1").textContent;
const helpIcon = () => container.querySelector(".topbar .topbar-help");
const tab = (label) => [...container.querySelectorAll(".settings-screen button")].find((button) => button.textContent.trim() === label);

async function renderApp() {
  await act(async () => root.render(<App />));
  await settle();
}

it("opens a HelpLink's topic section from a page and goes back to that page", async () => {
  await renderApp();
  await click(navItem("Logs"));
  const link = container.querySelector("[data-logs-page] a.help-link");
  expect(link.getAttribute("href")).toBe("#help/settings/device");
  await click(link);
  expect(topbarTitle()).toBe("Help");
  expect(container.querySelector(".help-topic-title").textContent).toBe("Settings");
  expect(document.activeElement).toBe(container.querySelector("#help-device"));
  await click(container.querySelector(".help-back"));
  expect(container.querySelector(".help-back")).toBeNull();
  expect(topbarTitle()).toBe("Logs");
});

it("opens an InfoTip's Learn more section from the pinned bubble", async () => {
  await renderApp();
  await click(navItem("Logs"));
  await click(container.querySelector("[data-logs-page] .info-tip-button"));
  const more = container.querySelector("[data-logs-page] .info-tip.pinned .info-tip-more");
  expect(more.textContent).toBe("Learn more");
  await click(more);
  expect(document.activeElement).toBe(container.querySelector("#help-server"));
  expect(container.querySelector(".help-back").textContent).toBe("Back to Logs");
});

it("opens the active Settings tab's section from the help icon and never leaks it to the next page", async () => {
  await renderApp();
  await click(navItem("Settings"));
  for (const [label, anchor] of [["Device", "device"], ["Settings", "settings"], ["Appearance", "appearance"]]) {
    await click(tab(label));
    await click(helpIcon());
    expect(container.querySelector(".help-topic-title").textContent).toBe("Settings");
    expect(document.activeElement, label).toBe(container.querySelector(`#help-${anchor}`));
    await click(container.querySelector(".help-back"));
    expect(topbarTitle()).toBe("Settings");
  }
  // Settings unmounts; its report goes with it, so the next page opens its own topic top.
  await click(tab("Device"));
  await click(navItem("Queue"));
  await click(helpIcon());
  expect(container.querySelector(".help-topic-title").textContent).toBe("Queue");
  expect(document.activeElement).toBe(container.querySelector(".help-topic-title"));
});

// SW-7502: a dialog's backdrop covers the top bar, so the dialog carries its own help button.
// Help replaces the page, so the dialog goes with it: no overlay or focus trap is left, and Back
// returns to the page.
it("opens Help from a dialog's own help button and leaves no overlay behind", async () => {
  await renderApp();
  await click(navItem("Logs"));
  await click(container.querySelector("[data-open-dialog]"));
  const dialogHelp = document.body.querySelector('.modal-backdrop [role="dialog"] button[aria-label="Help for this dialog"]');
  expect(dialogHelp).toBeTruthy();
  await click(dialogHelp);
  expect(topbarTitle()).toBe("Help");
  expect(container.querySelector(".help-topic-title").textContent).toBe("Logs");
  expect(document.body.querySelector(".modal-backdrop")).toBeNull();
  expect(container.contains(document.activeElement)).toBe(true);
  await click(container.querySelector(".help-back"));
  expect(topbarTitle()).toBe("Logs");
  expect(document.body.querySelector(".modal-backdrop")).toBeNull();
});
