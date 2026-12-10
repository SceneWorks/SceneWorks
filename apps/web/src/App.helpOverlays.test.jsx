// SW-7493 — a HelpLink inside an App-level overlay (the model library prompt, the workflow
// sharing choice, the fullscreen preview) opens Help in both UIs, and opening Help closes those
// overlays (the dropped-workflow offer too) rather than leaving them over the Help page. The
// leave guard still decides first, and a library relocation in flight holds Help back with a
// reason in its dialog.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { useAppContext } from "./context/AppContext.js";
import { HelpLink } from "./help/HelpLink.jsx";
import { usePageLeaveGuard } from "./hooks/usePageLeaveGuard.js";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { handleModelLibraryRejection, MODEL_LIBRARY_UNAVAILABLE_CODE } from "./modelLibrary.js";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";

const probe = vi.hoisted(() => ({ context: null, allowLeave: true, gate: null, validate: null }));

// The real gate, with its instance handed to the test and a relocation check the test answers.
vi.mock("./modelLibrary.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    createModelLibraryGate: (deps) => {
      probe.gate = actual.createModelLibraryGate({ ...deps, validate: (...args) => probe.validate(...args) });
      return probe.gate;
    },
  };
});

// The dropped-workflow controller, cut down to an offer a drop opens and dismiss closes. The real
// requests hook and host carry the request between App and it.
vi.mock("./hooks/useWorkflowDrop.js", async () => {
  const { useCallback, useState } = await import("react");
  return {
    useWorkflowDrop: () => {
      const [offer, setOffer] = useState(null);
      return {
        offer,
        importState: { busy: false, done: false, error: "" },
        missing: [],
        handleDroppedFile: useCallback((file) => setOffer({ file }), []),
        offerAssetWorkflow: useCallback((asset) => setOffer({ asset }), []),
        dismiss: useCallback(() => setOffer(null), []),
      };
    },
  };
});
vi.mock("./components/WorkflowDropPanel.jsx", () => ({ WorkflowDropPanel: () => <div data-overlay="drop" /> }));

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
  ModelLibraryDialog: ({ state }) => (
    <div data-overlay="library" data-status={state.status}>
      <HelpLink anchor="device" topic="settings">Library help</HelpLink>
    </div>
  ),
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
  probe.validate = async () => { throw new Error("no relocation expected"); };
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
afterEach(async () => { await unmountRoot(root, container); window.history.replaceState(null, "", "/"); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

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
  // A workflow image dropped on the window chrome opens the offer (its panel has no HelpLink).
  async drop() {
    const event = new Event("drop", { bubbles: true, cancelable: true });
    event.dataTransfer = { dropEffect: "copy", files: [new File(["png"], "shared.png", { type: "image/png" })], types: ["Files"] };
    await act(async () => { document.body.dispatchEvent(event); });
    return () => {};
  },
};

// The ways into Help that an overlay can be open for.
const ENTRIES = {
  // Cancelable, as a real click is, so the link's own handler (not its href) decides.
  async link() {
    await act(async () => {
      overlay("library").querySelector("a.help-link").dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
    });
  },
  icon: (ui) => click(container.querySelector(ui === "simple" ? ".su-topbar-help" : ".topbar .topbar-help")),
  nav: () => click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Help")),
  async history() {
    await act(async () => {
      window.history.pushState(null, "", "#help/settings");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
  },
};
const helpShown = () => container.querySelector(".help-home, .help-topic-title") !== null;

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

it.each([
  ["advanced", "icon", "library"], ["advanced", "icon", "drop"], ["advanced", "nav", "library"], ["advanced", "history", "embed"],
  ["simple", "icon", "library"], ["simple", "icon", "drop"], ["simple", "history", "embed"],
])("in the %s UI, opening Help from the %s closes the %s overlay too", async (ui, entry, name) => {
  await renderApp(ui);
  const settled = await OVERLAYS[name]();
  await settle();
  expect(overlay(name)).not.toBeNull();
  await ENTRIES[entry](ui);
  await settle();
  expect(helpShown()).toBe(true);
  expect(overlay(name)).toBeNull();
  await settled();
});

// A relocation is writing the library binding: Help does not open over it, and the dialog
// says why. Once the relocation settles, the same entry opens Help and closes the dialog.
it.each([
  ["advanced", "link"], ["advanced", "icon"], ["advanced", "history"],
  ["simple", "link"], ["simple", "icon"], ["simple", "history"],
])("in the %s UI, Help from the %s waits for a library relocation in flight", async (ui, entry) => {
  await renderApp(ui);
  await OVERLAYS.library();
  let answer;
  probe.validate = () => new Promise((resolve, reject) => { answer = reject; });
  let relocated;
  await act(async () => { relocated = probe.gate.relocate("/Volumes/Other"); });
  await settle();
  expect(overlay("library").dataset.status).toBe("relocating");

  await ENTRIES[entry](ui);
  await settle();
  expect(helpShown()).toBe(false);
  expect(overlay("library").dataset.status).toBe("relocating");
  expect(window.location.hash).toBe("");

  await act(async () => { answer(new Error("That folder is not a model library.")); await relocated; });
  await settle();
  expect(overlay("library").dataset.status).toBe("blocked");
  await ENTRIES[entry](ui);
  await settle();
  expect(helpShown()).toBe(true);
  expect(overlay("library")).toBeNull();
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

// Leaving a page closes the preview anyway; a preview opened over Help itself is closed by
// opening Help again, since the page does not change.
it("closes a preview opened over the Help page when its HelpLink opens another section", async () => {
  await renderApp("advanced");
  await ENTRIES.icon("advanced");
  await settle();
  expect(helpShown()).toBe(true);
  await OVERLAYS.preview();
  await settle();
  expect(overlay("preview")).not.toBeNull();
  await click(overlay("preview").querySelector("a.help-link"));
  await settle();
  expect(helpOpen()).toBe(true);
  expect(overlay("preview")).toBeNull();
});
