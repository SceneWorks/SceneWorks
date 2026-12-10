// SW-7493 — a HelpLink inside an App-level overlay (the model library prompt, the workflow
// sharing choice, the fullscreen preview) opens Help in both UIs, and opening Help closes those
// overlays rather than leaving them over the Help page. The leave guard still decides first.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { useAppContext } from "./context/AppContext.js";
import { HelpLink } from "./help/HelpLink.jsx";
import { usePageLeaveGuard } from "./hooks/usePageLeaveGuard.js";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { handleModelLibraryRejection, MODEL_LIBRARY_UNAVAILABLE_CODE } from "./modelLibrary.js";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";

const probe = vi.hoisted(() => ({ context: null, allowLeave: true }));

// A page in each UI that hands the test the app context; the Advanced one also holds a leave guard.
function AdvancedPage() {
  probe.context = useAppContext();
  usePageLeaveGuard(() => probe.allowLeave);
  return <section data-probe-page="" />;
}
function SimplePage() {
  probe.context = useAppContext();
  return <section data-probe-page="" />;
}
vi.mock("./screens/LogsScreen.jsx", () => ({ LogsScreen: () => <AdvancedPage /> }));
vi.mock("./simple/SimpleImageStudio.jsx", () => ({ SimpleImageStudio: () => <SimplePage /> }));

// Each overlay stands in with a HelpLink of its own.
vi.mock("./components/ModelLibraryDialog.jsx", () => ({
  ModelLibraryDialog: () => <div data-overlay="library"><HelpLink anchor="device" topic="settings">Library help</HelpLink></div>,
}));
vi.mock("./components/WorkflowEmbedNotice.jsx", async (importOriginal) => ({
  ...(await importOriginal()),
  WorkflowEmbedDecisionModal: () => <div data-overlay="embed"><HelpLink anchor="server" topic="settings">Sharing help</HelpLink></div>,
}));
vi.mock("./components/assetPanels.jsx", async (importOriginal) => ({
  ...(await importOriginal()),
  FullscreenPreview: () => <div data-overlay="preview"><HelpLink topic="settings">Preview help</HelpLink></div>,
}));

let root, container, simpleUi;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  window.innerWidth = 1440;
  probe.context = null;
  probe.allowLeave = true;
  simpleUi = false;
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project", name: "Project" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    return response([]);
  }));
});
afterEach(() => { unmountRoot(root, container); window.history.replaceState(null, "", "/"); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const overlay = (name) => document.querySelector(`[data-overlay="${name}"]`);
const helpOpen = () => container.querySelector(".help-topic-title")?.textContent === "Settings";

async function renderApp(ui) {
  simpleUi = ui === "simple";
  await act(async () => root.render(<App />));
  await settle();
  if (ui === "advanced") await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Logs"));
  await settle();
  expect(container.querySelector(".su-root") !== null).toBe(ui === "simple");
  expect(probe.context).not.toBeNull();
}

// Each overlay: how to open it, and what closing it for Help must leave behind.
const OVERLAYS = {
  async library() {
    const action = Object.assign(vi.fn(), { onAbandon: vi.fn() });
    const error = { code: MODEL_LIBRARY_UNAVAILABLE_CODE, context: { availability: "installed_external_unavailable", modelId: "model" } };
    await act(async () => { expect(handleModelLibraryRejection(error, action)).toBe(true); });
    // Help abandons the blocked action, so nothing resumes behind the user's back.
    return () => { expect(action.onAbandon).toHaveBeenCalledTimes(1); expect(action).not.toHaveBeenCalled(); };
  },
  async embed() {
    let held;
    await act(async () => { held = probe.context.confirmWorkflowEmbeddingBeforeGeneration(); });
    // Help cancels the held generation, the same as choosing Settings does.
    return async () => { await expect(held).resolves.toBe(false); };
  },
  async preview() {
    await act(async () => probe.context.setPreviewAsset({ id: "asset-1", type: "image", status: "completed", projectId: "project" }));
    return () => {};
  },
};

it.each([
  ["advanced", "library"], ["advanced", "embed"], ["advanced", "preview"],
  ["simple", "library"], ["simple", "embed"],
])("in the %s UI, a HelpLink in the %s overlay opens Help and closes the overlay", async (ui, name) => {
  await renderApp(ui);
  const settled = await OVERLAYS[name]();
  await settle();
  expect(overlay(name)).not.toBeNull();
  await click(overlay(name).querySelector("a.help-link"));
  await settle();
  expect(helpOpen()).toBe(true);
  expect(overlay(name)).toBeNull();
  await settled();
});

it.each(["advanced", "simple"])("in the %s UI, the help icon closes an open overlay too", async (ui) => {
  await renderApp(ui);
  await OVERLAYS.library();
  await settle();
  expect(overlay("library")).not.toBeNull();
  await click(container.querySelector(ui === "simple" ? ".su-topbar-help" : ".topbar .topbar-help"));
  await settle();
  expect(overlay("library")).toBeNull();
  expect(container.querySelector(".help-screen, .help-home, .help-topic-title")).not.toBeNull();
});

it("keeps the overlay and the page when the page's leave guard refuses", async () => {
  await renderApp("advanced");
  await OVERLAYS.library();
  await settle();
  probe.allowLeave = false;
  await click(overlay("library").querySelector("a.help-link"));
  await settle();
  expect(helpOpen()).toBe(false);
  expect(overlay("library")).not.toBeNull();
  expect(container.querySelector("[data-probe-page]")).not.toBeNull();
  probe.allowLeave = true;
  await click(overlay("library").querySelector("a.help-link"));
  await settle();
  expect(helpOpen()).toBe(true);
  expect(overlay("library")).toBeNull();
});
