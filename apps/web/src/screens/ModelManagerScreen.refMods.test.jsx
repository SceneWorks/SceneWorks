// Saved RefMods are managed on the Models page, beside LoRAs: their own tab with the import form, running
// download imports and the library, a place in the page's search and family filter, and the tab that the
// studios' "Manage RefMods" opens.

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setInput, setSelect, unmountRoot } from "../testUtils/dom.js";

const REF_MODS = [
  { id: "refmod_ada", name: "Ada", conceptType: "identity", kind: "video", mode: "encode", tokenCount: 8192,
    installState: "installed", recipe: { name: "Ada" }, baseModel: "minimax_h3_ref" },
  { id: "refmod_dance", name: "Dance", conceptType: "pose_motion", kind: "video", tokenCount: 1024, installState: "installed" },
];
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return { ...actual, apiFetch: vi.fn(async (path) => (path === "/api/v1/ref-mods?projectId=project_1" ? REF_MODS : {})) };
});

import { AppContext } from "../context/AppContext.js";
import { chooseMenuItem } from "../testUtils/refMods.js";
import { ModelManagerScreen } from "./ModelManagerScreen.jsx";

const H3 = { id: "minimax_h3_ref", name: "MiniMax-H3 References", type: "video", family: "minimax-h3", capabilities: [],
  loraCompatibility: { families: ["minimax-h3"] }, limits: { maxRefMods: 4 }, installState: "missing" };
const FLUX = { id: "flux_dev", name: "FLUX", type: "image", family: "flux", capabilities: [],
  loraCompatibility: { families: ["flux"] }, installState: "missing" };

describe("RefMods on the Models page", () => {
  let container;
  let root;
  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(overrides = {}) {
    const value = {
      token: "t", activeProject: { id: "project_1" }, jobs: [], loras: [], models: [H3, FLUX], presets: [],
      jobAction: vi.fn(), setActiveView: vi.fn(), sendRefModToVideo: vi.fn(), sendRefModToImage: vi.fn(),
      openRefModCreation: vi.fn(), ...overrides,
    };
    await act(async () => root.render(<AppContext.Provider value={value}><ModelManagerScreen /></AppContext.Provider>));
    await act(async () => {});
    return value;
  }
  const tab = (text) => [...container.querySelectorAll('[role="tab"]')].find((node) => node.textContent.includes(text));
  const names = () => [...container.querySelectorAll(".refmod-catalog-item strong")].map((node) => node.textContent);
  const button = (text) => [...container.querySelectorAll("button")].find((node) => node.textContent === text);

  it("lists, imports and hands on saved RefMods in their own tab", async () => {
    const context = await render({
      jobs: [
        { id: "job_import", type: "ref_mod_import", status: "running", progress: 0.3, payload: {}, result: {} },
        { id: "job_done", type: "ref_mod_import", status: "completed", progress: 1, payload: {}, result: {} },
      ],
    });
    expect(tab("RefMods").textContent).toBe("RefMods2");
    expect(names()).toEqual([]);
    await click(tab("RefMods"));
    expect(names()).toEqual(["Ada", "Dance"]);
    // The import form is open here, as the LoRA one is.
    expect(container.querySelector('input[aria-label="Import RefMod files"]')).toBeTruthy();
    expect(container.querySelectorAll(".lora-import-progress .local-job-stack > *")).toHaveLength(1);

    await click(button("Use in Video Studio"));
    expect(context.sendRefModToVideo).toHaveBeenCalledWith(REF_MODS[0]);
    await click(button("Use in Image Studio"));
    expect(context.sendRefModToImage).toHaveBeenCalledWith(REF_MODS[0]);
    await chooseMenuItem(container.querySelector(".refmod-catalog-item"), "More actions for Ada", "Reuse recipe");
    expect(context.openRefModCreation).toHaveBeenCalledWith(REF_MODS[0]);
    await click(button("Create one in Training Studio"));
    expect(context.openRefModCreation).toHaveBeenLastCalledWith();
  });

  it("includes RefMods in the page's search and family filter", async () => {
    await render();
    await act(async () => setInput(container.querySelector('input[aria-label="Search models"]'), "danc"));
    expect(tab("Search Results").textContent).toContain("1");
    expect(names()).toEqual(["Dance"]);
    await act(async () => setInput(container.querySelector('input[aria-label="Search models"]'), "nothing like this"));
    expect(container.textContent).toContain("No models, LoRAs or RefMods match");
    await act(async () => setInput(container.querySelector('input[aria-label="Search models"]'), ""));

    await click(tab("RefMods"));
    const family = container.querySelector('select[aria-label="Filter by family"]');
    await act(async () => setSelect(family, "flux"));
    expect(names()).toEqual([]);
    expect(container.textContent).toContain("No RefMods match flux.");
    await act(async () => setSelect(family, "minimax-h3"));
    expect(names()).toEqual(["Ada", "Dance"]);
  });

  it("opens on the RefMods tab when a studio asks for it, once", async () => {
    const studioLaunch = { id: "launch-models", view: "Models", tab: "refmod" };
    await render({ studioLaunch });
    expect(tab("RefMods").getAttribute("aria-selected")).toBe("true");
    await unmountRoot(root, container);
    ({ container, root } = mountRoot());
    await render({ studioLaunch });
    expect(tab("RefMods").getAttribute("aria-selected")).toBe("false");
  });
});
