import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppContext } from "../context/AppContext.js";
import { ImageEditSourcePickerField, MediaSourcePickerField, MediaSourcePickerModal, VideoSourcePickerField } from "./AssetPicker.jsx";
import { DatasetAddDialog } from "./DatasetAddDialog.jsx";
import { trainingApi } from "../api/trainingResources.js";
import { projectFileBlob } from "../api/datasetPickerResources.js";
import { assetsApi } from "../api/assetsResources.js";
import { VideoSourcePanel } from "../screens/videoStudio/VideoSourcePanel.jsx";
import { useVideoReferences } from "../screens/videoStudio/useVideoReferences.js";

vi.mock("../api/trainingResources.js", () => ({ trainingApi: { datasets: vi.fn(), dataset: vi.fn() } }));
vi.mock("../api/datasetPickerResources.js", () => ({ projectFileBlob: vi.fn() }));
vi.mock("../api/assetsResources.js", () => ({ assetsApi: { item: vi.fn() } }));

let root;
let container;
let app;
const library = { id: "library", projectId: "p1", type: "image", displayName: "Library" };
const datasets = [{ id: "d1", name: "Portraits" }, { id: "d2", name: "More portraits" }, { id: "v1", name: "Clips" }];
const details = {
  d1: { ...datasets[0], items: [{ id: "one", assetId: "library", path: "images/edited.png", displayName: "Edited portrait" }, { id: "two", path: "images/two.png", displayName: "Second portrait" }] },
  d2: { ...datasets[1], items: [{ id: "three", path: "images/three.png", displayName: "Third portrait" }] },
  v1: { ...datasets[2], modality: "video", items: [{ id: "clip", path: "clips/clip.mp4", displayName: "Dataset clip" }] },
};
const tabs = () => [...document.querySelectorAll('[role="tab"]')];
const tab = (name) => tabs().find((node) => node.textContent.startsWith(name));
const cards = () => [...document.querySelectorAll('[role="option"]')];
const button = (name) => [...document.querySelectorAll("button")].find((node) => node.textContent.trim() === name);
const click = async (node) => act(async () => node.click());
async function chooseDataset(id) {
  await act(async () => {
    const select = document.querySelector('select[aria-label="Dataset"]');
    select.value = id;
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
}
async function render(ui) {
  await act(async () => root.render(<AppContext.Provider value={app}>{ui}</AppContext.Provider>));
}
async function openDataset(ui) {
  await render(ui);
  const opener = document.querySelector('button[aria-haspopup="dialog"]');
  if (opener) await click(opener);
  await click(tab("Dataset"));
  await vi.waitFor(() => expect(document.querySelector('select[aria-label="Dataset"]')).toBeTruthy());
  await act(async () => {});
}

beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  app = { activeProject: { id: "p1" }, token: "secret" };
  trainingApi.datasets.mockResolvedValue(datasets);
  trainingApi.dataset.mockImplementation(async (_project, id) => details[id]);
  projectFileBlob.mockResolvedValue(new Blob(["saved pixels"], { type: "image/png" }));
});
afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.resetAllMocks();
});

describe("Dataset sources across the shared picker family", () => {
  it.each([false, true])("keeps pending restored dataset references when confirming a mixed selection (lookup resolved=%s)", async (resolveBeforeConfirm) => {
    let finish;
    const source = { id: "dataset-item:d1:one", projectId: "p1", type: "image", datasetOwned: true, origin: "dataset_source", displayName: "Saved dataset source" };
    assetsApi.item.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    const onChange = vi.fn();
    await render(<ImageEditSourcePickerField assets={[library]} projectId="p1" values={[source.id]} multiple reuseDatasetSources onChange={onChange} />);
    await click(container.querySelector('button[aria-haspopup="dialog"]'));
    await click(cards()[0]);
    if (resolveBeforeConfirm) await act(async () => finish(source));
    expect(document.querySelector(".asset-picker-footer").textContent).toContain("2 selected");
    await click(button("Use Selection"));
    expect(onChange).toHaveBeenCalledWith([source.id, library.id]);
    expect(trainingApi.datasets).not.toHaveBeenCalled();
    expect(projectFileBlob).not.toHaveBeenCalled();
    if (!resolveBeforeConfirm) await act(async () => finish(source));
  });

  it.each(["unchanged", "library", "upload"])("confirms an existing dataset source from %s without visiting Dataset", async (selection) => {
    const source = { id: "dataset-item:d1:one", projectId: "p1", type: "image", datasetOwned: true, origin: "dataset_source", displayName: "Saved dataset source" };
    const onChange = vi.fn();
    const importAsset = vi.fn(async () => ({ id: "uploaded", projectId: "p1", type: "image", origin: "upload" }));
    await render(<ImageEditSourcePickerField assets={[library, source]} projectId="p1" values={[source.id]} multiple reuseDatasetSources onChange={onChange} importAsset={importAsset} />);
    await click(button("Change"));
    if (selection === "upload") {
      await click(tab("File Upload"));
      await act(async () => {
        const input = document.querySelector('input[type="file"]');
        Object.defineProperty(input, "files", { configurable: true, value: [new File(["upload"], "uploaded.png", { type: "image/png" })] });
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
    } else {
      if (selection === "library") await click(cards()[0]);
      await click(button("Use Selection"));
    }
    expect(onChange).toHaveBeenCalledWith([source.id, ...(selection === "library" ? [library.id] : selection === "upload" ? ["uploaded"] : [])]);
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(importAsset).toHaveBeenCalledTimes(selection === "upload" ? 1 : 0);
    expect(trainingApi.datasets).not.toHaveBeenCalled();
    expect(projectFileBlob).not.toHaveBeenCalled();
  });

  it("preserves Video Studio dataset-backed frames and references after a restart", async () => {
    const noop = () => {};
    let uploads = 0;
    function VideoSession({ saved = { assets: [library], first: "", last: "", references: [] } }) {
      const [assets, setAssets] = React.useState(saved.assets);
      const [first, setFirst] = React.useState(saved.first);
      const [last, setLast] = React.useState(saved.last);
      const [references, setReferences] = React.useState(saved.references);
      useVideoReferences({
        hasRestoredSource: true, selectedAssetId: null, selectedAsset: null, launchRequest: null,
        assets, assetCatalogComplete: true, personTracks: [], selectedModel: null,
        sourceAssetId: first, lastFrameAssetId: last, mode: "reference_to_video",
        setSourceAssetId: setFirst, setLastFrameAssetId: setLast, setReferenceAssetIds: setReferences,
        setSourceClipAssetId: noop, setBridgeRightClipAssetId: noop,
        setReferenceClipAssetId: noop, setSourceClipAssetIds: noop, setPersonTrackId: noop,
      });
      return <>
        <VideoSourcePanel mode="reference_to_video" h3Keyframes imageAssets={assets} characters={[]}
          activeProject={{ id: "p1" }} sourceAssetId={first} lastFrameAssetId={last} referenceAssetIds={references}
          setSourceAssetId={setFirst} setSourceAssetOrigin={noop} setLastFrameAssetId={setLast} setReferenceAssetIds={setReferences}
          importAsset={async (file) => {
            const asset = { id: `video-dataset-import-${++uploads}`, projectId: "p1", type: "image", origin: "upload", displayName: file.name };
            setAssets((current) => [...current, asset]);
            return asset;
          }} />
        <output>{JSON.stringify({ assets, first, last, references })}</output>
      </>;
    }
    await render(<VideoSession key="initial" />);
    for (const label of ["First frame", "Last frame", "Reference images"]) {
      const field = [...container.querySelectorAll(".asset-picker-field")].find((node) => node.querySelector(".asset-picker-label").textContent === label);
      await click(field.querySelector('button[aria-haspopup="dialog"]'));
      await click(tab("Dataset"));
      await vi.waitFor(async () => {
        await act(async () => {});
        expect(cards()).toHaveLength(2);
      });
      await click(cards()[0]);
      await click(button("Use Selection"));
    }
    const snapshot = JSON.parse(container.querySelector("output").textContent);
    expect(uploads).toBe(3);
    expect(snapshot).toMatchObject({ first: "video-dataset-import-1", last: "video-dataset-import-2", references: ["video-dataset-import-3"] });
    await render(<VideoSession key="restarted" saved={snapshot} />);
    expect(JSON.parse(container.querySelector("output").textContent)).toEqual(snapshot);
    expect(container.querySelectorAll(".asset-preview-chip")).toHaveLength(3);
    expect(assetsApi.item).not.toHaveBeenCalled();
  });

  it("restores a saved dataset source preview without adding it to the Assets tab", async () => {
    const id = "dataset-item:d1:one";
    assetsApi.item.mockResolvedValue({ id, projectId: "p1", type: "image", datasetOwned: true, origin: "dataset_source", displayName: "Edited portrait" });
    await render(<ImageEditSourcePickerField assets={[library]} value={id} onChange={vi.fn()} reuseDatasetSources />);
    await vi.waitFor(() => expect(container.textContent).toContain("Edited portrait"));
    expect(assetsApi.item).toHaveBeenCalledWith("p1", id, "secret", { signal: expect.any(AbortSignal) });
    await click(button("Change"));
    expect(cards().map((card) => card.querySelector("strong").textContent)).toEqual(["Library"]);
    await click(tab("Dataset"));
    await vi.waitFor(() => expect(cards()).toHaveLength(2));
    expect(cards()[0].getAttribute("aria-selected")).toBe("true");
    expect(projectFileBlob).not.toHaveBeenCalled();
  });

  it("aborts a restored source lookup when switching workspaces and ignores its late result", async () => {
    let finish;
    const id = "dataset-item:d1:one";
    assetsApi.item.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    await render(<ImageEditSourcePickerField assets={[]} projectId="p1" value={id} onChange={vi.fn()} />);
    const signal = assetsApi.item.mock.calls[0][3].signal;
    assetsApi.item.mockRejectedValue(new Error("Not found"));
    app = { ...app, activeProject: { id: "p2" } };
    await render(<ImageEditSourcePickerField assets={[]} projectId="p2" value={id} onChange={vi.fn()} />);
    expect(signal.aborted).toBe(true);
    await act(async () => finish({ id, projectId: "p1", type: "image", displayName: "Old workspace portrait" }));
    expect(container.textContent).not.toContain("Old workspace portrait");
  });

  it("loads the workspace catalog only when Dataset is opened and browses saved files", async () => {
    await render(<ImageEditSourcePickerField assets={[library]} projectId="p1" onChange={vi.fn()} />);
    await click(document.querySelector('button[aria-haspopup="dialog"]'));
    expect(trainingApi.datasets).not.toHaveBeenCalled();
    expect(tabs().map((node) => node.firstChild.textContent)).toEqual(["Assets", "File Upload", "Character", "Dataset"]);
    await click(tab("Dataset"));
    await vi.waitFor(async () => {
      await act(async () => {});
      expect(trainingApi.datasets).toHaveBeenCalledWith("p1", "secret", { signal: expect.any(AbortSignal) });
    });
    expect([...document.querySelectorAll("select option")].map((node) => node.textContent)).toEqual(datasets.map((dataset) => dataset.name));
    expect(cards().map((node) => node.querySelector("strong").textContent)).toEqual(["Edited portrait", "Second portrait"]);
    expect(trainingApi.dataset).toHaveBeenCalledTimes(1);
    await chooseDataset("d2");
    expect(cards()[0].textContent).toContain("Third portrait");
    expect(projectFileBlob).not.toHaveBeenCalled();
  });

  it.each([false, true])("reuses saved image sources without importing them (multiple=%s)", async (multiple) => {
    const onChange = vi.fn();
    const importAsset = vi.fn(async (file) => ({ id: `imported-${file.name}` }));
    await openDataset(<ImageEditSourcePickerField assets={[library]} importAsset={importAsset} multiple={multiple} projectId="p1" onChange={onChange} reuseDatasetSources />);
    await click(cards()[0]);
    await click(cards()[1]);
    expect(cards().filter((node) => node.getAttribute("aria-selected") === "true")).toHaveLength(multiple ? 2 : 1);
    expect(document.querySelector('[role="listbox"]').getAttribute("aria-multiselectable")).toBe(multiple ? "true" : null);
    await click(button("Use Selection"));
    expect(onChange).toHaveBeenCalledWith(multiple ? ["dataset-item:d1:one", "dataset-item:d1:two"] : "dataset-item:d1:two");
    expect(importAsset).not.toHaveBeenCalled();
    expect(projectFileBlob).not.toHaveBeenCalled();
  });

  it("retains multi selections across datasets and tabs without changing their order", async () => {
    const onConfirm = vi.fn();
    const importAsset = vi.fn(async (file) => ({ id: file.name }));
    await openDataset(<MediaSourcePickerModal assets={[library]} importAsset={importAsset} initialSelectedIds={["library"]} multiple reuseDatasetSources onCancel={vi.fn()} onConfirm={onConfirm} title="References" />);
    await click(cards()[0]);
    await chooseDataset("d2");
    await click(cards()[0]);
    await click(tab("Assets"));
    await click(button("Use Selection"));
    expect(onConfirm).toHaveBeenCalledWith(["library", "dataset-item:d1:one", "dataset-item:d2:three"]);
    expect(importAsset).not.toHaveBeenCalled();
  });

  it("resolves dataset selections when a later File Upload confirms a mixed multi-selection", async () => {
    const onChange = vi.fn();
    const importAsset = vi.fn(async (file) => ({ id: `imported-${file.name}`, type: "image" }));
    await openDataset(<ImageEditSourcePickerField assets={[]} importAsset={importAsset} multiple projectId="p1" onChange={onChange} reuseDatasetSources />);
    await click(cards()[0]);
    await click(tab("File Upload"));
    await act(async () => {
      const input = document.querySelector('input[type="file"]');
      Object.defineProperty(input, "files", { configurable: true, value: [new File(["upload"], "uploaded.png", { type: "image/png" })] });
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(onChange).toHaveBeenCalledWith(["dataset-item:d1:one", "imported-uploaded.png"]);
    expect(importAsset).toHaveBeenCalledTimes(1);
    expect(importAsset.mock.calls[0][0].name).toBe("uploaded.png");
    expect(projectFileBlob).not.toHaveBeenCalled();
  });

  it("keeps video filtering and single-select double-click confirmation", async () => {
    const onChange = vi.fn();
    const importAsset = vi.fn(async () => ({ id: "imported-clip" }));
    await openDataset(<VideoSourcePickerField assets={[]} importAsset={importAsset} projectId="p1" onChange={onChange} />);
    expect(cards()).toHaveLength(0);
    await chooseDataset("v1");
    expect(cards()).toHaveLength(1);
    await act(async () => cards()[0].dispatchEvent(new MouseEvent("dblclick", { bubbles: true })));
    expect(onChange).toHaveBeenCalledWith("imported-clip");
  });

  it("offers Dataset even without the optional Character tab and keeps audio filtering", async () => {
    await openDataset(<MediaSourcePickerField assets={[]} mediaKind="audio" showCharacters={false} projectId="p1" onChange={vi.fn()} />);
    expect(tab("Character")).toBeUndefined();
    expect(tab("Dataset")).toBeTruthy();
    expect(cards()).toHaveLength(0);
  });

  it("shows catalog errors with a working retry and an empty workspace state", async () => {
    trainingApi.datasets.mockRejectedValueOnce(new Error("Offline")).mockResolvedValueOnce([]);
    await openDataset(<ImageEditSourcePickerField assets={[]} projectId="p1" onChange={vi.fn()} />);
    expect(document.querySelector('[role="alert"]').textContent).toContain("Offline");
    await click(button("Retry"));
    expect(document.body.textContent).toContain("No datasets in this workspace");
  });

  it("retains successful imports when another file fails, so retry does not duplicate them", async () => {
    const onChange = vi.fn();
    const importAsset = vi.fn().mockResolvedValueOnce({ id: "first" }).mockRejectedValueOnce(new Error("Disk full")).mockResolvedValueOnce({ id: "second" });
    await openDataset(<MediaSourcePickerField assets={[]} importAsset={importAsset} multiple projectId="p1" onChange={onChange} />);
    await click(cards()[0]); await click(cards()[1]);
    await click(button("Use Selection"));
    expect(onChange).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain("Disk full");
    await click(button("Use Selection"));
    expect(importAsset).toHaveBeenCalledTimes(3);
    expect(onChange).toHaveBeenCalledWith(["first", "second"]);
  });

  it("ignores a late detail response after switching workspaces", async () => {
    let finish;
    trainingApi.dataset.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    const ui = <ImageEditSourcePickerField assets={[]} onChange={vi.fn()} />;
    await openDataset(ui);
    app = { ...app, activeProject: { id: "p2" } };
    trainingApi.datasets.mockResolvedValue([]);
    await render(ui);
    await act(async () => finish(details.d1));
    expect(cards()).toHaveLength(0);
    expect(document.body.textContent).toContain("No datasets in this workspace");
  });

  it("aborts file reads on close without confirming a cancelled selection", async () => {
    let finish;
    projectFileBlob.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    const onChange = vi.fn();
    const importAsset = vi.fn();
    await openDataset(<MediaSourcePickerField assets={[]} importAsset={importAsset} projectId="p1" onChange={onChange} />);
    await click(cards()[0]);
    await click(button("Use Selection"));
    const signal = projectFileBlob.mock.calls[0][3].signal;
    await click(button("Close"));
    expect(signal.aborted).toBe(true);
    await act(async () => finish(new Blob(["image"])));
    expect(importAsset).not.toHaveBeenCalled();
    expect(onChange).not.toHaveBeenCalled();
  });
});

describe("Dataset in the editor/dataset/pose/keypoint dialog", () => {
  it("shows over-cap dataset reference imports in Library so rejected selections can be removed", async () => {
    const onImport = vi.fn();
    const onAdd = vi.fn();
    function ReferencePicker() {
      const [assets, setAssets] = React.useState([]);
      const [memberIds, setMemberIds] = React.useState([]);
      return <DatasetAddDialog assets={assets} memberIds={memberIds} onAdd={onAdd} onClose={vi.fn()} onImport={async (files) => {
        onImport(files);
        const uploaded = files.map((file) => ({ id: `uploaded-${file.name}`, projectId: "p1", type: "image", displayName: file.name }));
        setAssets(uploaded);
        // One reference slot remains: the first image is attached, the second is rejected.
        setMemberIds([uploaded[0].id]);
        return { complete: false, rejectedIds: [uploaded[1].id] };
      }} />;
    }
    await openDataset(<ReferencePicker />);
    await click(cards()[0]); await click(cards()[1]);
    await click(button("Add 2"));
    expect(tab("Asset Library").getAttribute("aria-selected")).toBe("true");
    const libraryCards = [...document.querySelectorAll('.dataset-add-modal > .dataset-add-grid [role="option"]')];
    expect(libraryCards).toHaveLength(1);
    expect(libraryCards[0].textContent).toContain("two.png");
    expect(libraryCards[0].getAttribute("aria-selected")).toBe("true");
    await click(libraryCards[0]);
    expect(button("Add").disabled).toBe(true);
    expect(onImport).toHaveBeenCalledTimes(1);
    expect(onAdd).not.toHaveBeenCalled();
  });

  it.each([false, true])("passes selected dataset files through the caller's existing import flow (multiple=%s)", async (multiple) => {
    const onImport = vi.fn();
    const onAdd = vi.fn();
    await openDataset(<DatasetAddDialog assets={[]} multiple={multiple} onImport={onImport} onAdd={onAdd} onClose={vi.fn()} />);
    await click(cards()[0]); await click(cards()[1]);
    expect(cards().filter((node) => node.getAttribute("aria-selected") === "true")).toHaveLength(multiple ? 2 : 1);
    await click(button(multiple ? "Add 2" : "Add"));
    expect(onImport.mock.calls[0][0].map((file) => file.name)).toEqual(multiple ? ["edited.png", "two.png"] : ["two.png"]);
    expect(onAdd).not.toHaveBeenCalled();
  });
});
