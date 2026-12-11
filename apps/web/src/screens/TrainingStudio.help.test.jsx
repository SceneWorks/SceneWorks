// SW-7502: the top-bar help icon follows Training Studio's action row and the RefMod creation
// mode, opening the matching section of docs/help/pages/training-studio.md.
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { settle } from "../testUtils/dom.js";
import { helpIconTarget, testHelpActions } from "../testUtils/helpTarget.js";
import { AppContext } from "../context/AppContext.js";
import { HelpActionsContext } from "../help/helpActions.js";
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
    jobs: [], models: [], assets: [], characters: [], loras: [],
    trainingDatasets: [], trainingDatasetsProjectId: "project",
    trainingTargets: { targets: [] }, trainingPresets: { presets: [] },
    setActiveView: vi.fn(), refreshTrainingDatasets: vi.fn(), jobAction: vi.fn(),
    createRefModJob: vi.fn(), sendRefModToVideo: vi.fn(),
    ...overrides,
  };
}

let root;
let container;
let helpActions;
beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  helpActions = testHelpActions();
});
afterEach(() => { act(() => root.unmount()); container.remove(); });

async function render(element) {
  await act(async () => root.render(<HelpActionsContext.Provider value={helpActions}>{element}</HelpActionsContext.Provider>));
  await settle({ microtasks: 10 });
}

async function click(label) {
  const button = [...container.querySelectorAll("button")].find((item) => item.textContent === label);
  expect(button, label).toBeTruthy();
  await act(async () => button.click());
  await settle({ microtasks: 10 });
}

const target = () => helpIconTarget(helpActions, "advanced", "Train");

it("opens the section for the selected action and RefMod mode", async () => {
  await render(<AppContext.Provider value={context()}><TrainingStudio /></AppContext.Provider>);
  expect(target()).toEqual({ topic: "training-studio", anchor: "new-training" });

  await click("Continue training");
  expect(target()).toEqual({ topic: "training-studio", anchor: "continue-training" });

  await click("RefMod");
  expect(target()).toEqual({ topic: "training-studio", anchor: "one-refmod" });
  await click("Batch from datasets");
  expect(target()).toEqual({ topic: "training-studio", anchor: "batch-from-datasets" });

  await click("New training");
  expect(target()).toEqual({ topic: "training-studio", anchor: "new-training" });
});

it("opens Before you start while no workspace is open, and reports nothing for Train on Data Sets", async () => {
  await render(<AppContext.Provider value={context({ activeProject: null })}><TrainingStudio /></AppContext.Provider>);
  expect(target()).toEqual({ topic: "training-studio", anchor: "before-you-start" });

  await render(<AppContext.Provider value={context()}><TrainingStudio mode="datasets" /></AppContext.Provider>);
  expect([...helpActions.reports].some(({ declaration, facets }) => declaration.page === "Train" && Object.keys(facets).length)).toBe(false);
});

// The base-model gate covers New training and Data Sets; Continue training and RefMod stay open.
it("opens Before you start while the trainable-base-model gate covers the page", async () => {
  const gated = context({
    models: [{ id: "sdxl", name: "SDXL", installState: "missing" }],
    trainingTargets: { targets: [{ id: "sdxl_lora", label: "SDXL LoRA", baseModel: "sdxl" }] },
  });
  await render(<AppContext.Provider value={gated}><TrainingStudio /></AppContext.Provider>);
  expect(container.textContent).toContain("Training needs a trainable base model");
  expect(target()).toEqual({ topic: "training-studio", anchor: "before-you-start" });
  await click("Continue training");
  expect(target()).toEqual({ topic: "training-studio", anchor: "continue-training" });
  await click("RefMod");
  expect(target()).toEqual({ topic: "training-studio", anchor: "one-refmod" });

  await render(<AppContext.Provider value={gated}><TrainingStudio mode="datasets" /></AppContext.Provider>);
  expect(helpIconTarget(helpActions, "advanced", "LibraryDataSets")).toEqual({ topic: "data-sets", anchor: "before-you-start" });
});
