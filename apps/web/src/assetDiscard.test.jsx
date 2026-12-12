import React, { act, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { assetsApi } from "./api/assetsResources.js";
import { AppStaticContext, AppLiveContext } from "./context/AppContext.js";
import { useAssetActions } from "./hooks/useAssetActions.js";
import { LibraryScreen } from "./screens/LibraryScreen.jsx";
import { CharacterAssets } from "./screens/characterPanels.jsx";
import { deferred } from "./testUtils/async.js";
import { settle } from "./testUtils/dom.js";

const noop = () => {};
const character = { id: "c", name: "Ada" };
const asset = {
  id: "picture", projectId: "p", type: "image", displayName: "Portrait",
  url: "/api/v1/projects/p/files/assets/images/picture.png",
  file: { path: "assets/images/picture.png", mimeType: "image/png" },
  recipe: { normalizedSettings: { characterId: "c" } },
  status: { trashed: false },
};
const discarded = {
  ...asset, status: { trashed: true },
  url: "/api/v1/projects/p/files/trash/picture/picture.png",
  file: { ...asset.file, path: "trash/picture/picture.png" },
};

function Host({ gallery }) {
  const [assets, setAssets] = useState([{ ...asset, origin: gallery === "Assets" ? "image_studio" : "character_studio" }]);
  const [error, setError] = useState("");
  const purgeAssetRef = useRef(null);
  const actions = useAssetActions({ token: "token", setAssets, setError, setSelectedAssetId: noop, purgeAssetRef });
  const context = {
    assets, activeProject: { id: "p", name: "Project" }, characters: [character],
    selectedAsset: assets[0], imageModels: [], ...actions,
    setPreviewAsset: noop, setSelectedAssetId: noop, setActiveView: noop,
  };
  return <AppStaticContext.Provider value={context}>
    <AppLiveContext.Provider value={{ jobs: [] }}>
      {gallery === "Assets" ? <LibraryScreen /> : (
        <CharacterAssets assets={assets} selectedCharacter={character} projectId="p" onPreview={noop} {...actions} />
      )}
      {error && <span role="alert">{error}</span>}
    </AppLiveContext.Provider>
  </AppStaticContext.Provider>;
}

describe("discarded image previews", () => {
  let container;
  let root;
  const button = (label) => [...container.querySelectorAll("button")].find((item) => item.textContent.startsWith(label));
  const click = async (element) => { await act(async () => element.click()); };
  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
  });

  it.each(["Assets", "Character assets"])("moves %s images out of the active grid and loads the new Trashcan URL", async (gallery) => {
    const origin = gallery === "Assets" ? "image_studio" : "character_studio";
    const item = vi.spyOn(assetsApi, "item")
      .mockResolvedValueOnce({ id: asset.id, status: "trashed" })
      .mockResolvedValueOnce({ ...discarded, origin });
    vi.spyOn(assetsApi, "purge").mockResolvedValue({ status: "purged" });
    await act(async () => root.render(<Host gallery={gallery} />));
    expect(container.querySelector('img[src*="assets/images/picture.png"]')).not.toBeNull();
    await click(button("Discard"));
    expect(item).toHaveBeenNthCalledWith(1, "p", "picture", "token", { method: "DELETE" });
    expect(item).toHaveBeenNthCalledWith(2, "p", "picture", "token");
    expect(container.querySelector("img")).toBeNull();
    await click(button("Trashcan"));
    expect(container.querySelector('img[src*="trash/picture/picture.png"]')).not.toBeNull();
    expect(container.querySelector('img[src*="assets/images/picture.png"]')).toBeNull();
    await click(button("Purge"));
    // The purge itself loads lazily (hooks/assetPurge.js); let it finish.
    await settle({ lazy: true });
    expect(container.querySelector("img")).toBeNull();
  });

  it("keeps a successfully discarded image out of Assets if refreshing its new URL fails", async () => {
    const refresh = deferred();
    vi.spyOn(assetsApi, "item")
      .mockResolvedValueOnce({ id: asset.id, status: "trashed" })
      .mockImplementationOnce(() => refresh.promise);
    await act(async () => root.render(<Host gallery="Assets" />));
    await click(button("Discard"));
    expect(container.querySelector("img")).toBeNull();
    await act(async () => refresh.reject(new Error("Refresh failed")));
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector('[role="alert"]').textContent).toBe("Refresh failed");
  });

  it("keeps the image active if discarding fails", async () => {
    vi.spyOn(assetsApi, "item").mockRejectedValue(new Error("Discard failed"));
    await act(async () => root.render(<Host gallery="Assets" />));
    await click(button("Discard"));
    expect(container.querySelector('img[src*="assets/images/picture.png"]')).not.toBeNull();
    expect(container.querySelector('[role="alert"]').textContent).toBe("Discard failed");
  });
});
