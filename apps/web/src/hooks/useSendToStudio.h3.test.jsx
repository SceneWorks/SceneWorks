import React, { act } from "react";
import { expect, it, vi } from "vitest";
import { assetsApi } from "../api/assetsResources.js";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { useSendToStudio } from "./useSendToStudio.js";

it("loads the full take recipe before composing a replacement branch", async () => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  const { container, root } = mountRoot();
  const props = {
    setSelectedAssetId: vi.fn(),
    setStudioLaunch: vi.fn(),
    setActiveView: vi.fn(),
    activeProjectRef: { current: { id: "h3-project" } },
    stableHydrateLaunchDomains: vi.fn(async () => ({ ok: true })),
    closePreview: vi.fn(),
    token: "token",
  };
  const take = {
    id: "linked-take", projectId: "h3-project", type: "video",
    h3Continuity: { version: 2, parentAssetId: "parent" },
    recipe: {
      mode: "extend_clip", model: "minimax_h3", seed: 42,
      normalizedSettings: {
        sourceClipAssetId: "parent",
        h3Continuity: { protection: { preset: "gentle", front: { frame: "origin", startStep: 2 } } },
      },
    },
    generationSet: { recipe: { mode: "extend_clip", model: "minimax_h3", seed: 14 } },
  };
  const load = vi.spyOn(assetsApi, "item").mockResolvedValue(take);
  let actions;
  function Probe() {
    actions = useSendToStudio(props).context;
    return null;
  }
  try {
    await act(async () => root.render(<Probe />));
    const summary = {
      id: take.id, projectId: take.projectId, type: "video", listView: "summary",
      h3Continuity: take.h3Continuity,
    };
    await act(async () => actions.sendAssetRecipeToVideo(summary, { replaceH3Take: true, keepSeed: true }));
    expect(load).toHaveBeenCalledWith("h3-project", take.id, "token");
    expect(props.setStudioLaunch).toHaveBeenCalledWith(expect.objectContaining({
      view: "Video", recipe: take.recipe, assetId: take.id, replaySeed: 42,
      h3RecipeAssetId: take.id, replaceH3Take: true,
    }));
  } finally {
    load.mockRestore();
    await unmountRoot(root, container);
  }
});
