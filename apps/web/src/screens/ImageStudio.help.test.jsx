// SW-7499 — Image Studio reports its sub-view to the help icon: the open prompt tool, Batch, the
// open settings tab and the mode, each resolving to its section of the image-studio topic.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { contexts, topics } from "virtual:help-topics";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";

vi.mock("../api.js", async (importOriginal) => ({ ...await importOriginal(), apiFetch: vi.fn(async () => ({})) }));

import { AppContext } from "../context/AppContext.js";
import { HelpActionsContext, useHelpActions } from "../help/helpActions.js";
import { resolveHelpTarget } from "../help/helpContext.js";
import { reportedSubViews } from "../help/useHelpSubView.js";
import { ImageStudio } from "./ImageStudio.jsx";
import { waitForLazyScreenImports } from "../components/LazyScreen.jsx";
import { openPromptTool, promptToolButton, settingsTab } from "./imageStudio/studioTestUtils.js";

const MODEL = {
  id: "z_image_turbo",
  name: "Z Image Turbo",
  type: "image",
  family: "z-image",
  capabilities: ["text_to_image", "edit_image"],
  defaults: { resolution: "1024x1024" },
  limits: { resolutions: ["1024x1024"] },
  loraCompatibility: {},
  ui: {},
};

const context = (overrides = {}) => ({
  token: "t", activeProject: { id: "p", name: "P" }, assets: [], characters: [], createImageJob: vi.fn(),
  createPreset: vi.fn(), refinePrompt: vi.fn(), deleteAsset: vi.fn(), purgeAsset: vi.fn(), gpuOptions: [],
  imageModels: [MODEL], importAsset: vi.fn(), latestImageAssets: [], recentImageAssets: [], studioLaunch: null,
  imageLocalJobs: [], loras: [], jobAction: vi.fn(), rememberLocalGenerationJob: vi.fn(), setActiveView: vi.fn(),
  setPreviewAsset: vi.fn(), presets: [], requestedGpu: "", selectedAsset: null, setRequestedGpu: vi.fn(),
  updateAssetStatus: vi.fn(), ...overrides,
});

let root, container, shell;
function Shell({ children }) {
  shell = useHelpActions(() => {});
  return <HelpActionsContext.Provider value={shell}>{children}</HelpActionsContext.Provider>;
}
const target = () => resolveHelpTarget({ contexts, topics }, {
  mode: "advanced", page: "Image", subView: reportedSubViews({ mode: "advanced", page: "Image", reports: [...shell.reports] }),
});
const button = (selector, text) => [...container.querySelectorAll(selector)].find((node) => node.textContent.trim() === text);

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  ({ root, container } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); vi.clearAllMocks(); });

async function render(value) {
  await act(async () => root.render(<Shell><AppContext.Provider value={value}><ImageStudio /></AppContext.Provider></Shell>));
  await act(async () => {});
}

it("opens the section for the open prompt tool, Batch, settings tab or mode", async () => {
  await render(context());
  // The Model & output tab is open by default.
  expect(target()).toEqual({ topic: "image-studio", anchor: "model--output" });
  await click(settingsTab("Sampling", container));
  expect(target()).toEqual({ topic: "image-studio", anchor: "sampling" });
  // Choosing the open tab again closes it; the mode's section applies.
  await click(settingsTab("Sampling", container));
  expect(target()).toEqual({ topic: "image-studio", anchor: "text" });
  await openPromptTool("Refine", container);
  expect(target()).toEqual({ topic: "image-studio", anchor: "refine-my-prompt" });
  await click(promptToolButton("Refine", container));
  await click(container.querySelector(".batch-toggle"));
  expect(target()).toEqual({ topic: "image-studio", anchor: "prompt-list" });
  await click(button('[role="tab"]', "Edit"));
  expect(target()).toEqual({ topic: "image-studio", anchor: "dataset-batch" });
  await click(container.querySelector(".batch-toggle"));
  expect(target()).toEqual({ topic: "image-studio", anchor: "edit" });
});

// SW-7505: the Prompt guide dialog's own help button resolves to its section, not the open tab's.
it("opens the Prompt guide section while the Prompt guide dialog is open", async () => {
  await render(context());
  await click(button("button", "Prompt guide"));
  expect(target()).toEqual({ topic: "image-studio", anchor: "prompt-guide" });
  await act(async () => waitForLazyScreenImports());
  const close = [...document.body.querySelectorAll('[role="dialog"] button')].find((node) => node.textContent.trim() === "Close");
  await click(close);
  expect(target()).toEqual({ topic: "image-studio", anchor: "model--output" });
});

it("links the empty results and the empty LoRA list to their sections", async () => {
  await render(context());
  expect(container.querySelector('.empty-panel a.help-link[href="#help/image-studio/latest-batch"]')).not.toBeNull();
  await click(settingsTab("LoRAs", container));
  await click(container.querySelector(".lora-add"));
  expect(container.querySelector('.lora-pick-empty a.help-link[href="#help/image-studio/loras"]')).not.toBeNull();
});

it("reports nothing while the model gate covers the studio, and links the gate to help", async () => {
  await render(context({ imageModels: [] }));
  expect(target()).toEqual({ topic: "image-studio", anchor: null });
  expect(container.querySelector('a.help-link[href="#help/image-studio/getting-an-image-model"]')).not.toBeNull();
});
