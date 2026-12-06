import React, { act, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { assetsApi } from "./api/assetsResources.js";
import { AppStaticContext, AppLiveContext } from "./context/AppContext.js";
import { useAssetActions } from "./hooks/useAssetActions.js";
import { LibraryScreen } from "./screens/LibraryScreen.jsx";
import { CharacterAssets } from "./screens/characterPanels.jsx";
import { deferred } from "./testUtils/async.js";
import { setInput, setSelect } from "./testUtils/dom.js";

const character = { id: "c1", name: "Ada" };
const otherCharacter = { id: "c2", name: "Grace" };
const project = { id: "p1", name: "Project" };
const noop = () => {};

function fixture(gallery) {
  const base = { projectId: "p1", type: "image", origin: gallery === "Assets" ? "image_studio" : "character_studio" };
  return [
    { ...base, id: "a1", displayName: "Portrait", tags: ["portrait"], recipe: { prompt: "night street", normalizedSettings: { characterId: "c1" } } },
    { ...base, id: "a2", displayName: "Second shot", tags: ["night", "outdoors"], metadata: { characterReferences: [{ characterId: "c1" }] } },
    { ...base, id: "a3", displayName: "Daylight", tags: [], recipe: { normalizedSettings: { characterId: "c1" } } },
    { ...base, id: "trash", displayName: "Old night", status: { trashed: true }, recipe: { normalizedSettings: { characterId: "c1" } } },
    { ...base, id: "other", origin: "character_studio", displayName: "Other character night", recipe: { normalizedSettings: { characterId: "c2" } } },
  ];
}

// Use the real tag-saving action and the real split providers, so swallowed API
// errors, persisted per-asset tags, and gallery wiring are exercised together.
function Host({ gallery, initialAssets, selectedCharacter = character, onPreview = noop, detailAssetId }) {
  const [assets, setAssets] = useState(initialAssets);
  const [, setError] = useState("");
  const purgeAssetRef = useRef(null);
  const actions = useAssetActions({ token: "token", setAssets, setError, purgeAssetRef });
  const context = {
    activeProject: project, assets, characters: [character, otherCharacter],
    selectedAsset: assets.find((asset) => asset.id === detailAssetId),
    imageModels: [], ...actions, setPreviewAsset: onPreview,
    setSelectedAssetId: noop, setActiveView: noop,
  };
  return (
    <AppStaticContext.Provider value={context}>
      <AppLiveContext.Provider value={{ jobs: [] }}>
        {gallery === "Assets" ? <LibraryScreen /> : (
          <CharacterAssets assets={assets} selectedCharacter={selectedCharacter} projectId="p1" onPreview={onPreview} {...actions} />
        )}
      </AppLiveContext.Provider>
    </AppStaticContext.Provider>
  );
}

describe("bulk asset tags and Character asset search", () => {
  let container;
  let root;
  let saveTags;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    saveTags = vi.spyOn(assetsApi, "tags");
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
  });

  const button = (text) => [...container.querySelectorAll("button")].find((item) => item.textContent === text);
  const click = async (element) => { await act(async () => element.click()); };
  const input = async (element, value) => { await act(async () => setInput(element, value)); };
  const search = () => container.querySelector('input[type="search"]');
  const tagInput = () => container.querySelector(".batch-tag-picker input");
  const selectResults = async () => click([...container.querySelectorAll("button")].find((item) => item.textContent.startsWith("Select all")));

  function saveFrom(assets) {
    saveTags.mockImplementation(async (_projectId, id, _token, options) => ({
      ...assets.find((asset) => asset.id === id), ...JSON.parse(options.body),
    }));
  }

  for (const gallery of ["Assets", "Character assets"]) {
    it(`adds multiple tags to search-selected ${gallery}, preserving each asset's existing tags`, async () => {
      const assets = fixture(gallery);
      saveFrom(assets);
      await act(async () => root.render(<Host gallery={gallery} initialAssets={assets} />));
      await input(search(), "  NIGHT  ");
      await selectResults();
      expect(container.querySelector(".batch-selection-bar").textContent).toContain("2 selected");
      await click(button("Add tags"));
      await input(tagInput(), " Portrait, Cinematic, cinematic, , outdoors ");
      await click(button("Apply tags"));

      expect(saveTags).toHaveBeenCalledTimes(2);
      expect(saveTags).toHaveBeenCalledWith("p1", "a1", "token", expect.objectContaining({
        body: JSON.stringify({ tags: ["portrait", "cinematic", "outdoors"] }),
      }));
      expect(saveTags).toHaveBeenCalledWith("p1", "a2", "token", expect.objectContaining({
        body: JSON.stringify({ tags: ["night", "outdoors", "portrait", "cinematic"] }),
      }));
      expect(container.querySelector(".batch-tag-outcome").textContent).toContain("Tags added to 2 assets.");
      expect(tagInput()).toBeNull();
      await input(search(), "cinematic");
      expect(container.querySelectorAll(".asset-tile")).toHaveLength(2);
      expect(container.querySelectorAll(".asset-tile-tags")).toHaveLength(2);

      // Adding the same tags again needs no writes and never creates duplicates.
      await click(button("Add tags"));
      await input(tagInput(), "CINEMATIC");
      await click(button("Apply tags"));
      expect(saveTags).toHaveBeenCalledTimes(2);
    });
  }

  it("reports partial API failures and retries only assets still missing the tags", async () => {
    const assets = fixture("Character assets");
    saveFrom(assets);
    const save = saveTags.getMockImplementation();
    let fail = true;
    saveTags.mockImplementation((...args) => {
      if (args[1] === "a2" && fail) throw new Error("Tag limit exceeded");
      return save(...args);
    });
    await act(async () => root.render(<Host initialAssets={assets} />));
    await input(search(), "night");
    await selectResults();
    await click(button("Add tags"));
    await input(tagInput(), "cinematic");
    await click(button("Apply tags"));
    const outcome = container.querySelector(".batch-tag-outcome");
    expect(outcome.getAttribute("role")).toBe("alert");
    expect(outcome.textContent).toContain("Tags added to 1 asset. 1 failed.");
    expect(outcome.textContent).toContain("Tag limit exceeded");
    expect(tagInput().value).toBe("cinematic");
    fail = false;
    await click(button("Apply tags"));
    expect(saveTags.mock.calls.map((call) => call[1])).toEqual(["a1", "a2", "a2"]);
    expect(container.querySelector(".batch-tag-outcome").getAttribute("role")).toBe("status");
  });

  it("blocks sidebar tag additions and removals while a bulk save is pending", async () => {
    const assets = fixture("Assets");
    const pending = deferred();
    saveFrom(assets);
    saveTags.mockImplementationOnce(() => pending.promise);
    await act(async () => root.render(<Host gallery="Assets" initialAssets={assets} detailAssetId="a2" />));
    await input(search(), "night");
    await selectResults();
    await click(button("Add tags"));
    await input(tagInput(), "cinematic");
    await click(button("Apply tags"));

    const sidebarInput = container.querySelector('input[aria-label="Add asset tag"]');
    const removeTag = container.querySelector('button[aria-label="Remove outdoors tag"]');
    expect(sidebarInput.disabled).toBe(true);
    expect(removeTag.disabled).toBe(true);
    expect(container.querySelector('.asset-tag-form button[type="submit"]').disabled).toBe(true);
    await click(removeTag);
    // Even a programmatic submit cannot bypass the guard while saving.
    await act(async () => container.querySelector(".asset-tag-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
    expect(saveTags.mock.calls.map((call) => call[1])).toEqual(["a1"]);

    await act(async () => pending.resolve({ ...assets[0], tags: ["portrait", "cinematic"] }));
    expect(saveTags.mock.calls.map((call) => call[1])).toEqual(["a1", "a2"]);
    expect(sidebarInput.disabled).toBe(false);
    expect(removeTag.disabled).toBe(false);
    expect(container.querySelector('.asset-tag-form button[type="submit"]').disabled).toBe(false);
    expect(saveTags.mock.calls[1][3].body).toBe(JSON.stringify({ tags: ["night", "outdoors", "cinematic"] }));
  });

  it("searches character asset names, prompts and tags, and keeps preview navigation inside the results", async () => {
    const assets = fixture("Character assets");
    const onPreview = vi.fn();
    await act(async () => root.render(<Host initialAssets={assets} onPreview={onPreview} />));
    for (const [query, expectedIds] of [["PORTRAIT", ["a1"]], ["street", ["a1"]], ["outdoors", ["a2"]]]) {
      await input(search(), query);
      const previews = [...container.querySelectorAll('button[aria-label^="Preview "]')];
      expect(previews).toHaveLength(expectedIds.length);
      await click(previews[0]);
      expect(onPreview.mock.lastCall[1].map((asset) => asset.id)).toEqual(expectedIds);
    }
    await input(search(), "does not exist");
    expect(container.textContent).toContain("No character assets match your search.");
    expect(button("Select all (0)").disabled).toBe(true);
    await input(search(), "");
    await selectResults();
    expect(container.querySelector(".batch-selection-bar").textContent).toContain("3 selected");
  });

  it("discards only selected character search results", async () => {
    const assets = fixture("Character assets");
    const requests = vi.spyOn(assetsApi, "item").mockImplementation(async (_projectId, id, _token, options) => (
      options?.method === "DELETE"
        ? { id, status: "trashed" }
        : { ...assets.find((asset) => asset.id === id), status: { trashed: true } }
    ));
    await act(async () => root.render(<Host initialAssets={assets} />));
    await input(search(), "night");
    await selectResults();
    await click([...container.querySelectorAll(".batch-selection-bar button")].find((item) => item.textContent === "Discard"));
    expect(requests.mock.calls.filter((call) => call[3]?.method === "DELETE").map((call) => call[1])).toEqual(["a1", "a2"]);
    expect(requests.mock.calls.filter((call) => !call[3]?.method).map((call) => call[1])).toEqual(["a1", "a2"]);
    expect(container.querySelectorAll('input[aria-label^="Select "]')).toHaveLength(0);
    expect(container.querySelector(".batch-selection-bar")).toBeNull();
  });

  it("moves selected character search results to the Assets Library", async () => {
    const assets = fixture("Character assets");
    // Refreshing characters is independent of the move and normally provided by App.
    // A direct callback here keeps the assertion focused on the shared selection wiring.
    const moveAssetToLibrary = vi.fn(async (asset) => asset);
    await act(async () => root.render(
      <AppStaticContext.Provider value={{ assets, characters: [character], moveAssetToLibrary }}>
        <CharacterAssets assets={assets} selectedCharacter={character} projectId="p1" />
      </AppStaticContext.Provider>,
    ));
    await input(search(), "night");
    await selectResults();
    await click(button("Move"));
    await act(async () => setSelect(container.querySelector('select[aria-label="Move target"]'), "__sceneworks_library__"));
    await click(button("Move 2 to library"));
    expect(moveAssetToLibrary.mock.calls.map((call) => call[0].id)).toEqual(["a1", "a2"]);
    expect(container.querySelector(".batch-selection-bar")).toBeNull();
  });

  it("clears selections on character and Trashcan switches", async () => {
    const assets = fixture("Character assets");
    await act(async () => root.render(<Host initialAssets={assets} />));
    await selectResults();
    await click(button("Add tags"));
    await input(tagInput(), "pending");
    await act(async () => root.render(<Host initialAssets={assets} selectedCharacter={otherCharacter} />));
    expect(container.querySelector(".batch-selection-bar")).toBeNull();
    expect(search().value).toBe("");
    await selectResults();
    expect(container.querySelector(".batch-selection-bar").textContent).toContain("1 selected");
    await click(button("Trashcan (0)"));
    expect(container.querySelector(".batch-selection-bar")).toBeNull();
    expect(saveTags).not.toHaveBeenCalled();
  });

  it("does not restore a cleared tagging form or outcome when an in-flight save finishes", async () => {
    const assets = fixture("Character assets");
    const pending = deferred();
    saveTags.mockReturnValue(pending.promise);
    await act(async () => root.render(<Host initialAssets={assets} />));
    await click(container.querySelector('input[aria-label="Select Portrait"]'));
    await click(button("Add tags"));
    await input(tagInput(), "cinematic");
    await click(button("Apply tags"));
    expect(button("Adding tags…").disabled).toBe(true);
    await click(button("Clear"));
    await click(container.querySelector('input[aria-label="Select Daylight"]'));
    await act(async () => pending.resolve({ ...assets[0], tags: ["portrait", "cinematic"] }));
    expect(container.querySelector(".batch-tag-outcome")).toBeNull();
    expect(tagInput()).toBeNull();
    expect(container.querySelector('input[aria-label="Select Daylight"]').checked).toBe(true);
    expect(container.querySelector('input[aria-label="Select Portrait"]').checked).toBe(false);
  });
});
