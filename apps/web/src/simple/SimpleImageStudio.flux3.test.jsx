import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { AppContext } from "../context/AppContext.js";
import { SimpleShell } from "./SimpleShell.jsx";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";

vi.mock("../api.js", async (importOriginal) => ({
  ...await importOriginal(), apiFetch: vi.fn(async () => ({})),
}));

let container;
let root;
beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  ({ container, root } = mountRoot());
});

it("adds and fills the first Ideogram edit reference slot", async () => {
  const model = {
    id: "ideogram_4_6_dev", name: "Ideogram 4.6 Dev", type: "image", installState: "installed",
    usable: true, capabilities: ["text_to_image", "edit_image"], defaults: { resolution: "1024x1024" },
    limits: { resolutions: ["1024x1024"] }, ui: { multiReference: true },
  };
  const image = { id: "ref", projectId: "project-1", type: "image", displayName: "Reference.png" };
  const context = {
    activeProject: { id: "project-1", name: "Default" }, assets: [image], recentImageAssets: [image],
    recentVideoAssets: [], jobs: [], imageModels: [model], models: [model], videoModels: [],
    audioModels: [], loras: [], imageLocalJobs: [], videoLocalJobs: [], audioLocalJobs: [],
    visibleWorkers: [], macCapabilities: null, setActiveView: vi.fn(),
  };
  await act(async () => root.render(<AppContext.Provider value={context}>
    <SimpleShell accent="teal" onAccentChange={() => {}} onModeChange={() => {}}
      onSimpleDefaultChange={() => {}} simpleDefault />
  </AppContext.Provider>));
  const button = (scope, name) => [...scope.querySelectorAll("button")].find((node) => node.textContent === name);
  await click(button(container, "Edit"));
  const picker = [...container.querySelectorAll("legend")]
    .find((legend) => legend.textContent === "Ordered reference images").parentElement;
  await click(button(picker, "Add reference image"));
  await click(button(picker, "Select image"));
  const dialog = document.body.querySelector('[role="dialog"]');
  expect(dialog.textContent).toContain("Choose image 1");
  await click(dialog.querySelector('small[title="ref"]').closest('[role="option"]'));
  await click(button(dialog, "Use Selection"));
  expect(picker.querySelector('.asset-preview-chip small[title="ref"]')).toBeTruthy();
});
afterEach(async () => {
  await unmountRoot(root, container);
  vi.clearAllMocks();
});

it.each([
  ["flux3_klein", "fp8r", "fp8r"],
  ["ideogram_4_6_dev", "fp8", "ideogram_4_6_fp8"],
  ["ideogram_4_6_dev", "nf4", "ideogram_4_6_nf4"],
])("submits the installed %s %s package from Simple when its worker advertises %s", async (id, tier, capability) => {
  const model = { id, name: id, type: "image", installState: "installed",
    usable: true, capabilities: ["text_to_image"], defaults: { resolution: "1024x1024" },
    limits: { resolutions: ["1024x1024"] }, hasVariantMatrix: true,
    variants: [{ variant: tier, installState: "installed" }], ui: {} };
  const createImageJob = vi.fn(async () => ({ id: "job-fp8r-simple" }));
  const context = {
    activeProject: { id: "project-1", name: "Default" }, assets: [], recentImageAssets: [],
    recentVideoAssets: [], jobs: [], imageModels: [model], models: [model], videoModels: [],
    audioModels: [], loras: [], imageLocalJobs: [], videoLocalJobs: [], audioLocalJobs: [],
    visibleWorkers: [{ status: "online", capabilities: [capability] }], macCapabilities: null,
    createImageJob, rememberLocalGenerationJob: vi.fn(), setActiveView: vi.fn(),
  };
  await act(async () => root.render(<AppContext.Provider value={context}>
    <SimpleShell accent="teal" onAccentChange={() => {}} onModeChange={() => {}}
      onSimpleDefaultChange={() => {}} simpleDefault />
  </AppContext.Provider>));
  const prompt = container.querySelector("textarea");
  expect(prompt).toBeTruthy();
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(prompt, "a fox");
    prompt.dispatchEvent(new Event("input", { bubbles: true }));
  });
  expect(container.querySelector(".quant-tier-picker")).toBeNull();
  const generate = [...container.querySelectorAll("button")].find((node) => node.textContent.includes("Generate"));
  await vi.waitFor(() => expect(generate?.disabled).toBe(false));
  expect(generate?.disabled).toBe(false);
  await act(async () => generate.click());
  expect(createImageJob).toHaveBeenCalledTimes(1);
  const payload = createImageJob.mock.calls[0][0];
  expect(payload.model).toBe(id);
  expect(payload.advanced.quantTier).toBe(tier);
  expect(payload.advanced).not.toHaveProperty("mlxQuantize");
  if (id === "ideogram_4_6_dev") {
    const mode = [...container.querySelectorAll("select")].find((select) => [...select.options].some((option) => option.value === "structured"));
    await act(async () => {
      mode.value = "structured";
      mode.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect([...container.querySelectorAll('[role="alert"]')].some((node) => node.textContent.includes("Enter a JSON caption object"))).toBe(true);
    expect(generate.disabled).toBe(true);
    await act(async () => generate.click());
    expect(createImageJob).toHaveBeenCalledTimes(1);
  }
});
