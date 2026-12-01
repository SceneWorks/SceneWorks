// SW-6056 — Training Studio offers "RefMod" as a third action beside New/Continue training, and it
// replaces the training configuration while selected (a RefMod is not a training run).
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { settle } from "../testUtils/dom.js";
import { AppContext } from "../context/AppContext.js";
import { TrainingStudio } from "./TrainingStudio.jsx";

vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return { ...actual, apiFetch: vi.fn(async (path) => (path === "/api/v1/ref-mods" ? [] : {})) };
});
vi.mock("../api/trainingResources.js", () => ({
  trainingApi: { savedRuns: vi.fn(async () => ({ jobs: [], nextOffset: null })), removeSavedRun: vi.fn() },
}));

function context(overrides = {}) {
  return {
    activeProject: { id: "project" }, token: "token", authenticated: true,
    jobs: [], models: [{ id: "sdxl", name: "SDXL", installState: "missing" }], assets: [], characters: [], loras: [],
    trainingDatasets: [], trainingDatasetsProjectId: "project",
    trainingTargets: { targets: [] }, trainingPresets: { presets: [] },
    setActiveView: vi.fn(), refreshTrainingDatasets: vi.fn(), jobAction: vi.fn(),
    createRefModJob: vi.fn(), sendRefModToVideo: vi.fn(),
    ...overrides,
  };
}

let root;
let container;
beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});
afterEach(() => { act(() => root.unmount()); container.remove(); });

async function click(label) {
  const button = [...container.querySelectorAll("button")].find((item) => item.textContent === label);
  expect(button, label).toBeTruthy();
  await act(async () => button.click());
  await settle({ microtasks: 10 });
}

it("switches to the RefMod panel and back to the training configuration", async () => {
  await act(async () => root.render(<AppContext.Provider value={context()}><TrainingStudio /></AppContext.Provider>));
  await settle({ microtasks: 10 });
  const actions = container.querySelector(".training-run-actions");
  expect([...actions.querySelectorAll("button")].map((b) => b.textContent)).toEqual([
    "New training", "Continue training", "RefMod",
  ]);
  expect(container.textContent).toContain("Configure the run");

  await click("RefMod");
  expect(container.querySelector(".refmod-studio")).toBeTruthy();
  expect(container.textContent).toContain("Create a RefMod");
  expect(container.textContent).toContain("Saved RefMods");
  expect(container.textContent).not.toContain("Configure the run");

  await click("New training");
  expect(container.querySelector(".refmod-studio")).toBeNull();
});

// SW-6062: Video Studio's "create one" link launches Training Studio straight onto its RefMod action.
it("opens the RefMod action from a Training Studio launch", async () => {
  const launch = { id: "launch-1", view: "Train", action: "refmod" };
  await act(async () =>
    root.render(<AppContext.Provider value={context({ studioLaunch: launch })}><TrainingStudio /></AppContext.Provider>),
  );
  await settle({ microtasks: 10 });
  expect(container.querySelector(".refmod-studio")).toBeTruthy();
  const refMod = [...container.querySelectorAll(".training-run-actions button")].find((b) => b.textContent === "RefMod");
  expect(refMod.getAttribute("aria-pressed")).toBe("true");
});
