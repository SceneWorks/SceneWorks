import React, { act, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { datasetMoveTarget } from "./assetBatch.jsx";
import { AppStaticContext, AppLiveContext } from "./context/AppContext.js";
import { LibraryScreen } from "./screens/LibraryScreen.jsx";
import { setInput, setSelect } from "./testUtils/dom.js";

const project = { id: "p1", name: "Project" };
const noop = () => {};
const base = { projectId: "p1", origin: "image_studio", tags: ["picked"] };
const initialAssets = [
  { ...base, id: "a1", type: "image", displayName: "Portrait", file: { mimeType: "image/png" } },
  { ...base, id: "a2", type: "image", displayName: "Second shot", file: { mimeType: "image/png" } },
  { ...base, id: "v1", type: "video", displayName: "Clip", file: { mimeType: "video/mp4" } },
];
const datasets = [
  { id: "ds1", name: "Portraits", modality: "image", status: "draft" },
  { id: "ds2", name: "Old set", modality: "image", status: "archived" },
  { id: "ds3", name: "Clips", modality: "video", status: "draft" },
];

function Host({ appendTrainingDatasetItems }) {
  const [assets] = useState(initialAssets);
  const context = {
    activeProject: project, assets, characters: [{ id: "c1", name: "Ada" }], imageModels: [],
    trainingDatasets: datasets, appendTrainingDatasetItems,
    moveAssetToCharacter: vi.fn(), setPreviewAsset: noop, setSelectedAssetId: noop, setActiveView: noop,
  };
  return (
    <AppStaticContext.Provider value={context}>
      <AppLiveContext.Provider value={{ jobs: [] }}>
        <LibraryScreen />
      </AppLiveContext.Provider>
    </AppStaticContext.Provider>
  );
}

describe("Assets page: move selected images to a training dataset", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
  });

  const buttons = () => [...container.querySelectorAll("button")];
  const button = (text) => buttons().find((item) => item.textContent === text);
  const click = async (element) => { await act(async () => element.click()); };
  const moveSelect = () => container.querySelector('select[aria-label="Move target"]');

  async function renderAndOpenMove(append) {
    await act(async () => root.render(<Host appendTrainingDatasetItems={append} />));
    // The Assets page offers "Select all" over a search's results.
    await act(async () => setInput(container.querySelector('input[type="search"]'), "picked"));
    await click(buttons().find((item) => item.textContent.startsWith("Select all")));
    await click(button("Move"));
    await act(async () => setSelect(moveSelect(), datasetMoveTarget("ds1")));
  }

  it("offers only active image datasets, grouped after the characters", async () => {
    await renderAndOpenMove(vi.fn());
    const groups = [...moveSelect().querySelectorAll("optgroup")].map((group) => [
      group.label,
      [...group.querySelectorAll("option")].map((option) => option.textContent),
    ]);
    expect(groups).toEqual([["Characters", ["Ada"]], ["Datasets", ["Portraits"]]]);
  });

  it("copies only the selected images in one request and reports the result", async () => {
    const append = vi.fn(async () => ({ addedItemIds: ["item_0002"], skippedAssetIds: ["a2"] }));
    await renderAndOpenMove(append);
    expect(container.querySelector(".batch-move-picker small").textContent).toContain("they stay in your library");

    await click(button("Add 2 images to dataset"));

    expect(append).toHaveBeenCalledTimes(1);
    expect(append).toHaveBeenCalledWith("ds1", ["a1", "a2"]);
    const notice = container.querySelector(".batch-move-outcome");
    expect(notice.getAttribute("role")).toBe("status");
    expect(notice.textContent).toContain("Added 1 image to “Portraits”. 1 already in the dataset.");
    // The images left the selection; the video (never sent) is still selected.
    expect(container.querySelector(".batch-selection-bar").textContent).toContain("1 selected");
    expect(moveSelect()).toBeNull();
  });

  it("keeps the selection and shows the server's refusal when the append fails", async () => {
    const append = vi.fn(async () => { throw new Error("Asset not found"); });
    await renderAndOpenMove(append);

    await click(button("Add 2 images to dataset"));

    const alert = container.querySelector(".batch-move-outcome");
    expect(alert.getAttribute("role")).toBe("alert");
    expect(alert.textContent).toContain("Could not add 2 images to “Portraits”. They remain selected. Asset not found");
    expect(container.querySelector(".batch-selection-bar").textContent).toContain("3 selected");
  });
});
