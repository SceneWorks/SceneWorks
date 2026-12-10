// SW-7493 — help links and sub-views in the Simple shell: a HelpLink and an InfoTip "Learn
// more" open their topic section with the screen as the way back, and a reported sub-view with
// no mapping falls back to the screen's "Simple UI" section.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { InfoTip } from "../components/InfoTip.jsx";
import { AppContext } from "../context/AppContext.js";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView } from "../help/useHelpSubView.js";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { SimpleShell } from "./SimpleShell.jsx";

// Queue stands in for any Simple screen that links to help and reports a sub-view. No topic
// maps `simple:queue/filter=running`, so the help icon falls back to the screen's section.
const QUEUE_HELP = { mode: "simple", page: "queue", facets: { filter: ["running"] } };
vi.mock("./SimpleQueue.jsx", () => ({
  SimpleQueue: () => {
    useHelpSubView(QUEUE_HELP, { filter: "running" });
    return (
      <section data-queue-screen="">
        <HelpLink anchor="device" topic="settings">Device settings help</HelpLink>
        <InfoTip help="settings#simple-ui">Settings note.</InfoTip>
      </section>
    );
  },
}));

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  ({ root, container } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); vi.restoreAllMocks(); });

const context = { activeProject: { id: "project-1", name: "Default" }, assets: [], jobs: [], models: [], loras: [], visibleWorkers: [], theme: "light", changeTheme: () => {} };
const title = () => container.querySelector(".su-topbar-title strong").textContent;
const back = () => container.querySelector(".help-back");

async function renderShell() {
  await act(async () => {
    root.render(
      <AppContext.Provider value={context}>
        <SimpleShell accent="teal" lockedToSimple={false} onAccentChange={() => {}} onModeChange={() => {}} onSimpleDefaultChange={() => {}} requestedScreen="queue" simpleDefault />
      </AppContext.Provider>,
    );
  });
}

it("opens a HelpLink's section from a Simple screen and goes back to it", async () => {
  await renderShell();
  await click(container.querySelector("[data-queue-screen] a.help-link"));
  expect(title()).toBe("Help");
  expect(container.querySelector(".help-topic-title").textContent).toBe("Settings");
  expect(document.activeElement).toBe(container.querySelector("#help-device"));
  expect(back().textContent).toBe("Back to Queue");
  await click(back());
  expect(title()).toBe("Queue");
});

it("opens an InfoTip's Learn more section from a Simple screen", async () => {
  await renderShell();
  await click(container.querySelector("[data-queue-screen] .info-tip-button"));
  await click(container.querySelector("[data-queue-screen] .info-tip-more"));
  expect(container.querySelector(".help-topic-title").textContent).toBe("Settings");
  expect(document.activeElement).toBe(container.querySelector("#help-simple-ui"));
});

it("falls back to the screen's Simple UI section for an unmapped sub-view", async () => {
  await renderShell();
  await click(container.querySelector(".su-topbar-help"));
  expect(container.querySelector(".help-topic-title").textContent).toBe("Queue");
  expect(document.activeElement).toBe(container.querySelector("#help-simple-ui"));
});
