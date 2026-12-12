// SW-6056 — "Use in Video Studio" for a saved RefMod: switch to Video, hydrate its domains, then
// launch Reference to Video on the RefMod's model with the RefMod preselected. A project switch
// during hydration, or a failed hydration, launches nothing.
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { useSendToStudio } from "./useSendToStudio.js";

describe("sendRefModToVideo / sendRefModToImage (SW-6056, SW-7369)", () => {
  let container;
  let root;
  let actions;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
  });

  async function mount(overrides) {
    const props = {
      setSelectedAssetId: vi.fn(),
      setStudioLaunch: vi.fn(),
      setActiveView: vi.fn(),
      imageModels: [],
      setEditorLaunch: vi.fn(),
      activeProjectRef: { current: { id: "project_1" } },
      stableHydrateLaunchDomains: vi.fn(async () => ({ ok: true })),
      closePreview: vi.fn(),
      token: "token",
      models: [],
      assets: [],
      setJobs: vi.fn(),
      ...overrides,
    };
    function Probe() {
      actions = useSendToStudio(props).context;
      return null;
    }
    await act(async () => root.render(<Probe />));
    return props;
  }

  it("launches Reference to Video on the RefMod's model with it preselected", async () => {
    const props = await mount();
    await act(async () => actions.sendRefModToVideo({ id: "refmod_ada", baseModel: "minimax_h3_ref" }));
    expect(props.setActiveView).toHaveBeenCalledWith("Video");
    expect(props.stableHydrateLaunchDomains).toHaveBeenCalledWith("Video", "project_1");
    expect(props.setStudioLaunch).toHaveBeenCalledWith(
      expect.objectContaining({
        view: "Video",
        refModId: "refmod_ada",
        model: "minimax_h3_ref",
        mode: "reference_to_video",
      }),
    );
  });

  it("launches Image Studio with the RefMod and leaves the model to it (SW-7369)", async () => {
    const props = await mount();
    await act(async () => actions.sendRefModToImage({ id: "refmod_ada", name: "Ada", baseModel: "minimax_h3_ref" }));
    expect(props.setActiveView).toHaveBeenCalledWith("Image");
    expect(props.stableHydrateLaunchDomains).toHaveBeenCalledWith("Image", "project_1");
    expect(props.setStudioLaunch).toHaveBeenCalledWith({
      id: expect.any(String), view: "Image", refModId: "refmod_ada", refModName: "Ada",
    });
  });

  it("launches nothing when hydration fails or the project changed meanwhile", async () => {
    const failed = await mount({ stableHydrateLaunchDomains: vi.fn(async () => ({ ok: false })) });
    await act(async () => actions.sendRefModToVideo({ id: "refmod_ada" }));
    expect(failed.setStudioLaunch).not.toHaveBeenCalled();

    const projectRef = { current: { id: "project_1" } };
    const switched = await mount({
      activeProjectRef: projectRef,
      stableHydrateLaunchDomains: vi.fn(async () => {
        projectRef.current = { id: "project_2" };
        return { ok: true };
      }),
    });
    await act(async () => actions.sendRefModToVideo({ id: "refmod_ada" }));
    expect(switched.setStudioLaunch).not.toHaveBeenCalled();

    await act(async () => actions.sendRefModToVideo(null));
    expect(switched.setActiveView).not.toHaveBeenCalledWith("Video", expect.anything());
  });
});

describe("openRefModCreation (SW-6062)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
  });

  it("opens Training Studio with a one-shot RefMod launch", async () => {
    const props = {
      setSelectedAssetId: vi.fn(),
      setStudioLaunch: vi.fn(),
      setActiveView: vi.fn(),
      imageModels: [],
      setEditorLaunch: vi.fn(),
      activeProjectRef: { current: { id: "project_1" } },
      stableHydrateLaunchDomains: vi.fn(async () => ({ ok: true })),
      closePreview: vi.fn(),
      token: "token",
      models: [],
      assets: [],
      setJobs: vi.fn(),
    };
    let actions;
    function Probe() {
      actions = useSendToStudio(props).context;
      return null;
    }
    await act(async () => root.render(<Probe />));
    await act(async () => actions.openRefModCreation());
    expect(props.setStudioLaunch).toHaveBeenCalledWith(
      expect.objectContaining({ view: "Train", action: "refmod", id: expect.any(String) }),
    );
    expect(props.setActiveView).toHaveBeenCalledWith("Train");

    // "Reuse recipe" carries the RefMod; "Manage RefMods" opens the Models page on its RefMods tab.
    const ada = { id: "refmod_ada", recipe: { shortEdge: 768 } };
    await act(async () => actions.openRefModCreation(ada));
    expect(props.setStudioLaunch).toHaveBeenLastCalledWith(expect.objectContaining({ view: "Train", recipeOf: ada }));
    await act(async () => actions.openRefModLibrary());
    expect(props.setStudioLaunch).toHaveBeenLastCalledWith(expect.objectContaining({ view: "Models", tab: "refmod" }));
    expect(props.setActiveView).toHaveBeenLastCalledWith("Models");
  });
});
