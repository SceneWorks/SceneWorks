import { readFileSync } from "node:fs";
import { join } from "node:path";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DatasetEditorPanel } from "./DatasetEditorPanel.jsx";
import { datasetCoverAsset } from "../../training/datasetPaths.js";
import { chooseMenuItem, click, openMenu, setFileInput, setInput, setSelect } from "../../testUtils/dom.js";
import { helpIconTarget, testHelpActions } from "../../testUtils/helpTarget.js";
import { HelpActionsContext } from "../../help/helpActions.js";

// The prompt-batch dialog talks to the app context and API; here it only needs to prove it opened
// for the open dataset.
vi.mock("../../components/DatasetPromptBatchDialog.jsx", () => ({
  DatasetPromptBatchDialog: ({ dataset }) => <div data-testid="prompt-batch-dialog">{dataset.id}</div>,
}));

// Build a full-but-inert prop bag; individual tests override only what they exercise.
// Empty `memberAssets` and a null Doctor report keep the caption grid and Dataset Doctor
// band in their empty states, so the panel renders without heavy fixtures.
function makeSessions(overrides = {}) {
  const onDeleteDataset = overrides.onDeleteDataset ?? vi.fn();
  const activeDataset =
    overrides.activeDataset === undefined
      ? { id: "ds-1", name: "Kelsie", version: 1, items: [] }
      : overrides.activeDataset;
  return {
    onDeleteDataset,
    props: {
      datasetSession: {
        loadingDatasets: false,
        onRefreshDatasets: vi.fn(),
        busyDatasetId: "",
        datasetThumbAsset: () => null,
        datasets: [{ id: "ds-1", name: "Kelsie", version: 1 }],
        startNewDataset: vi.fn(),
        openDataset: vi.fn(),
        activeDataset,
        selectedDatasetId: activeDataset?.id ?? "",
        datasetsError: "",
        datasetError: "",
        datasetMessage: "",
        draftName: activeDataset?.name ?? "",
        setDraftName: vi.fn(),
        dirty: false,
        discardDraft: vi.fn(),
        setAddDialogOpen: vi.fn(),
        renamePrefix: "item",
        setRenamePrefix: vi.fn(),
        renaming: false,
        memberAssets: [],
        applyOrderedNames: vi.fn(),
        setCaptionDialog: vi.fn(),
        health: { itemCount: 0, missingCaptions: 0, duplicateFilenames: 0, valid: false },
        canSave: false,
        saveValidity: { surfaced: [] },
        saveDataset: vi.fn(),
        savingDataset: false,
        unavailableAssetIds: [],
        removeUnavailableAsset: vi.fn(),
        onImportParquet: vi.fn(),
        onDeleteDataset,
        deletingDataset: overrides.deletingDataset ?? false,
      },
      captionSession: {
        captionDraftById: {},
        onPreview: vi.fn(),
        updateCaption: vi.fn(),
        captioning: false,
        addDialogOpen: false,
        selectedAssetIds: [],
        addAssets: vi.fn(),
        handleImport: vi.fn(),
        captionDialog: null,
        updateCaptionSetting: vi.fn(),
        runCaptionJob: vi.fn(),
        toggleCaptionExtraOption: vi.fn(),
        displayedCaptionPrompt: "",
        captionSettings: {},
        captionModelMissing: false,
        onDownloadCaptionModel: vi.fn(),
        captionModelSizeLabel: "",
        captionModelName: "JoyCaption",
      },
      doctorSession: {
        datasetDoctor: { report: null, loading: false },
        readinessByKey: new Map(),
        onToggleItemAck: vi.fn(),
      },
      config: {
        imageAssets: [],
        characters: [],
        associatedCharacterId: "",
        setActiveView: vi.fn(),
        importingAssets: false,
        gpuOptions: [],
      },
    },
  };
}

describe("DatasetEditorPanel delete affordance", () => {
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
  });

  // Delete lives in the ⋯ Dataset options menu (SW-7467).
  async function deleteItem() {
    const items = await openMenu(container, "Dataset options");
    return [...items.values()].find((item) => item.textContent.startsWith("Delet"));
  }

  it("offers Delete dataset… for a saved dataset and calls onDeleteDataset when chosen", async () => {
    const { onDeleteDataset, props } = makeSessions();
    await act(async () => {
      root.render(<DatasetEditorPanel {...props} />);
    });

    const item = await deleteItem();
    expect(item.textContent).toBe("Delete dataset…");
    expect(item.className).toContain("danger");
    expect(item.title).toBe("Permanently delete this dataset and all its images and captions");
    expect(item.disabled).toBe(false);

    await click(item);
    expect(onDeleteDataset).toHaveBeenCalledTimes(1);
  });

  it("shows a busy, disabled Delete item while a delete is in flight", async () => {
    const { props } = makeSessions({ deletingDataset: true });
    await act(async () => {
      root.render(<DatasetEditorPanel {...props} />);
    });

    const item = await deleteItem();
    expect(item.disabled).toBe(true);
    expect(item.textContent).toContain("Deleting");
  });

  it("hides Delete when no saved dataset is open", async () => {
    const { props } = makeSessions({ activeDataset: null });
    await act(async () => {
      root.render(<DatasetEditorPanel {...props} />);
    });

    expect(await deleteItem()).toBeUndefined();
    // Nothing dataset-scoped to delete, but the panel still renders its draft shell.
    expect(container.querySelector(".dataset-identity-actions")).not.toBeNull();
  });

  it("keeps Parquet-import failures visible and handled at the parent boundary", async () => {
    const onImportParquet = vi.fn(() => Promise.reject({ message: { detail: "not renderable" } }));
    const { props } = makeSessions();
    props.datasetSession.onImportParquet = onImportParquet;
    const unhandled = [];
    const onUnhandled = (event) => {
      unhandled.push(event.reason);
      event.preventDefault();
    };
    window.addEventListener("unhandledrejection", onUnhandled);

    try {
      await act(async () => root.render(<DatasetEditorPanel {...props} />));
      await chooseMenuItem(container, "Add images", "Import Parquet shards…");
      const input = [...document.body.querySelectorAll("label")]
        .find((label) => label.textContent.includes("Parquet file or folder"))
        .querySelector("input");
      await act(async () => {
        const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(input), "value")?.set;
        setter.call(input, "D:\\broken.parquet");
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await act(async () => {
        [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start import").click();
        await Promise.resolve();
      });

      expect(onImportParquet).toHaveBeenCalledTimes(1);
      expect(container.textContent).toContain("Could not start the Parquet import.");
      expect(unhandled).toEqual([]);
    } finally {
      window.removeEventListener("unhandledrejection", onUnhandled);
    }
  });
});

// sc-25685: an item's named caption fields are visible (read-only) on its caption card, and the
// add dialog accepts `.json` caption sidecars.
describe("DatasetEditorPanel named caption fields", () => {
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
  });

  function withMembers(namedCaptionsById = {}) {
    const activeDataset = {
      id: "ds-1",
      name: "Kelsie",
      version: 1,
      items: [
        { id: "item_1", assetId: "asset-a", caption: { text: "a" }, captions: { short: "a", tags: "x" } },
        { id: "item_2", assetId: "asset-b", caption: { text: "b" } },
      ],
    };
    const { props } = makeSessions({ activeDataset });
    const members = [
      { id: "asset-a", type: "image", displayName: "a.png", file: { path: "a.png" } },
      { id: "asset-b", type: "image", displayName: "b.png", file: { path: "b.png" } },
    ];
    props.datasetSession.memberAssets = members;
    props.datasetSession.health = { itemCount: 2, missingCaptions: 0, duplicateFilenames: 0, valid: true };
    props.captionSession.selectedAssetIds = ["asset-a", "asset-b"];
    props.captionSession.namedCaptionsById = namedCaptionsById;
    props.config.imageAssets = members;
    return props;
  }

  const namedHints = () =>
    [...container.querySelectorAll(".training-caption-named-fields")].map((node) => node.textContent);

  it("lists a saved item's named caption fields", async () => {
    await act(async () => root.render(<DatasetEditorPanel {...withMembers()} />));
    expect(namedHints()).toEqual(["+2 caption fields: short, tags"]);
  });

  it("lists a freshly imported item's named caption fields", async () => {
    await act(async () => root.render(<DatasetEditorPanel {...withMembers({ "asset-b": { long: "b long" } })} />));
    expect(namedHints()).toEqual(["+2 caption fields: short, tags", "+1 caption field: long"]);
  });

  it("accepts .json caption sidecars in the add dialog", async () => {
    const props = withMembers();
    props.captionSession.addDialogOpen = true;
    await act(async () => root.render(<DatasetEditorPanel {...props} />));
    const input = [...document.body.querySelectorAll('input[type="file"]')].find((node) => node.getAttribute("accept")?.includes("image/*"));
    expect(input.getAttribute("accept")).toContain(".json");
    expect(input.getAttribute("accept")).toContain(".txt");
  });
});

// sc-2126: subject masks — coverage, the generate action, per-image overlay, the empty-mask flag, and
// the replacement upload (with its field error surfaced on the owning card).
describe("DatasetEditorPanel subject masks", () => {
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
  });

  const items = [
    { id: "item_a", assetId: "asset-a", displayName: "a.png", path: "images/item_a.png" },
    { id: "item_b", assetId: "asset-b", displayName: "b.png", path: "images/item_b.png" },
  ];
  const members = items.map((item) => ({
    id: item.assetId,
    projectId: "proj-1",
    type: "image",
    displayName: item.displayName,
    file: { path: `training/datasets/ds-1/${item.path}`, mimeType: "image/png" },
  }));
  const report = {
    datasetId: "ds-1",
    total: 2,
    masked: 2,
    empty: 1,
    uploaded: 0,
    items: [
      { itemId: "item_a", hasMask: true, empty: false, source: "auto", maskPath: "training/datasets/ds-1/masks/aaa.png", updatedAt: "t1", revision: "r1" },
      { itemId: "item_b", hasMask: true, empty: true, source: "auto", maskPath: "training/datasets/ds-1/masks/bbb.png", updatedAt: "t1", revision: "r2" },
    ],
  };

  function maskProps(maskSession) {
    const { props } = makeSessions({ activeDataset: { id: "ds-1", name: "Kelsie", version: 2, items } });
    props.datasetSession.memberAssets = members;
    props.datasetSession.health = { itemCount: 2, missingCaptions: 2, duplicateFilenames: 0, valid: true };
    props.maskSession = { projectId: "proj-1", report, onGenerateMasks: vi.fn(), onUploadMask: vi.fn(), ...maskSession };
    return props;
  }

  const button = (text) => [...container.querySelectorAll("button")].find((node) => node.textContent.includes(text));
  const overlays = () => [...container.querySelectorAll("img.training-subject-mask-overlay")];
  const openTab = (label) => act(async () => [...container.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === label).click());
  const extrasRows = () => [...container.querySelectorAll('table[aria-label="Training extras"] tbody tr')].slice(1);

  // SW-7471: subject masks do not apply to clips, so the status line read "3 clips · 0 captioned · 0/3 masked".
  it("omits mask coverage for a video dataset", async () => {
    const props = maskProps({ report: { ...report, masked: 0, empty: 0, items: [] } });
    props.datasetSession.activeDataset = { ...props.datasetSession.activeDataset, modality: "video" };
    await act(async () => root.render(<DatasetEditorPanel {...props} />));
    const status = container.querySelector(".dataset-count");
    expect(status.textContent).toBe("2 clips · 0 captioned");
    expect(container.querySelector('[aria-label="Subject mask coverage"]')).toBeNull();
  });

  it("reports coverage, flags the empty mask in Training extras, and runs Subject masks", async () => {
    const props = maskProps();
    await act(async () => root.render(<DatasetEditorPanel {...props} />));

    expect(container.querySelector('[aria-label="Subject mask coverage"]').textContent).toBe("2/2 masked");
    expect(container.textContent).toContain("1 with no subject");
    // SW-7468: the card no longer carries mask state; the Subject mask column does.
    expect(container.querySelector(".training-caption-card").textContent).not.toContain("No subject in mask");
    await openTab("Training extras");
    const rows = extrasRows();
    expect(rows[0].textContent).not.toContain("No subject in mask");
    expect(rows[1].textContent).toContain("No subject in mask");
    expect(container.querySelector('[aria-label="Subject mask coverage"]').textContent).toBe("2/2 masked");
    await openTab("Images & captions");

    const generate = button("Subject masks");
    expect(generate.className).toContain("ai-action");
    expect(generate.title).toContain("Generate subject masks");
    await act(async () => generate.click());
    expect(props.maskSession.onGenerateMasks).toHaveBeenCalledTimes(1);
  });

  it("toggles a mask overlay on every masked image", async () => {
    const props = maskProps();
    await act(async () => root.render(<DatasetEditorPanel {...props} />));
    expect(overlays()).toHaveLength(0);

    await act(async () => button("Show masks").click());
    const shown = overlays();
    expect(shown).toHaveLength(2);
    expect(shown[0].getAttribute("src")).toContain("/api/v1/projects/proj-1/files/training/datasets/ds-1/masks/aaa.png?v=r1");
    expect(shown[1].getAttribute("alt")).toBe("Subject mask for b.png");

    await act(async () => button("Hide masks").click());
    expect(overlays()).toHaveLength(0);
  });

  it("ignores a report that belongs to another dataset", async () => {
    const props = maskProps({ report: { ...report, datasetId: "other" } });
    await act(async () => root.render(<DatasetEditorPanel {...props} />));
    expect(container.querySelector('[aria-label="Subject mask coverage"]')).toBeNull();
    expect(container.textContent).not.toContain("No subject in mask");
  });

  it("uploads a replacement mask from Training extras and shows the server's field error in that row", async () => {
    const onUploadMask = vi
      .fn()
      .mockResolvedValueOnce({})
      .mockRejectedValueOnce(new Error("Subject mask is 8x8 but the image is 16x8"));
    const props = maskProps({ onUploadMask });
    await act(async () => root.render(<DatasetEditorPanel {...props} />));
    expect(container.querySelector('input[aria-label="Upload subject mask for b.png"]'), "no upload on the card").toBeNull();
    await openTab("Training extras");

    const input = container.querySelector('input[aria-label="Upload subject mask for b.png"]');
    expect(input.getAttribute("accept")).toBe("image/png,image/jpeg,image/webp");
    const file = new File([new Uint8Array([1, 2, 3])], "mask.png", { type: "image/png" });
    const choose = async () => {
      Object.defineProperty(input, "files", { configurable: true, value: [file] });
      await act(async () => {
        input.dispatchEvent(new Event("change", { bubbles: true }));
        await Promise.resolve();
      });
    };

    await choose();
    expect(onUploadMask).toHaveBeenCalledWith(members[1], file);
    expect(container.querySelector('[role="alert"]')).toBeNull();

    await choose();
    const rows = extrasRows();
    expect(rows[1].querySelector('[role="alert"]').textContent).toContain("8x8 but the image is 16x8");
    expect(rows[0].querySelector('[role="alert"]')).toBeNull();

    // The first, successful upload revealed the overlay on the grid.
    await openTab("Images & captions");
    expect(overlays()).toHaveLength(2);
  });
});

// sc-24161: instruction-edit pairs. Each item is ordered references + the item image (target) + its
// caption (instruction). The rail reuses the Image Editor's ordered-reference affordances: visible
// 1-based ordinals, in-place reorder, and an Add that stops at the model's reference cap.
describe("DatasetEditorPanel edit-pair references (sc-24161)", () => {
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
  });

  const image = (id) => ({ id, type: "image", displayName: `${id}.png`, file: { path: `assets/${id}.png` } });
  const target = image("target");
  const refs = ["ref-a", "ref-b", "ref-c"].map(image);

  // A stateful harness so a reorder really re-renders through the panel, the way TrainingStudio's
  // `setItemReferences` drives it.
  function Harness({ referenceCap, initial, editPairsMode = false, onReferencesChange, members = [target], allowHoldout = false, setEditPairsMode = vi.fn() }) {
    const [drafts, setDrafts] = React.useState(initial);
    const [holdouts, setHoldouts] = React.useState({});
    const { props } = makeSessions();
    props.datasetSession.memberAssets = members;
    props.config.imageAssets = [...members, ...refs];
    props.captionSession.holdoutById = holdouts;
    if (allowHoldout) props.captionSession.onToggleHoldout = (id, on) => setHoldouts((current) => ({ ...current, [id]: on }));
    return (
      <DatasetEditorPanel
        {...props}
        editPairSession={{
          referenceCap,
          referenceDraftById: drafts,
          setItemReferences: (selectionId, ids) => {
            onReferencesChange?.(selectionId, ids);
            setDrafts((current) => ({ ...current, [selectionId]: ids }));
          },
          addItemReferences: vi.fn(),
          importItemReferences: vi.fn(),
          editPairsMode,
          setEditPairsMode,
        }}
      />
    );
  }

  const button = (label) => container.querySelector(`button[aria-label="${label}"]`);
  const ordinals = () =>
    [...container.querySelectorAll(".training-edit-ref-ordinal")].map((node) => node.textContent);

  it("shows ordered ordinals and reorders references in place", async () => {
    const onReferencesChange = vi.fn();
    await act(async () =>
      root.render(
        <Harness
          initial={{ target: ["ref-a", "ref-b", "ref-c"] }}
          onReferencesChange={onReferencesChange}
          referenceCap={10}
        />,
      ),
    );
    expect(ordinals()).toEqual(["Image 1", "Image 2", "Image 3"]);
    expect(container.textContent).toContain("3 / 10");
    expect(button("Move Image 1 earlier").disabled).toBe(true);

    await act(async () => button("Move Image 1 later").click());
    expect(onReferencesChange).toHaveBeenLastCalledWith("target", ["ref-b", "ref-a", "ref-c"]);

    await act(async () => button("Move Image 3 earlier").click());
    expect(onReferencesChange).toHaveBeenLastCalledWith("target", ["ref-b", "ref-c", "ref-a"]);

    await act(async () => button("Remove Image 1").click());
    expect(onReferencesChange).toHaveBeenLastCalledWith("target", ["ref-c", "ref-a"]);
    expect(ordinals()).toEqual(["Image 1", "Image 2"]);
    // The caption is the instruction once the item is an edit pair.
    expect(container.querySelector('textarea[aria-label="Caption for target.png"]').placeholder).toContain(
      "Edit instruction",
    );
  });

  it("retains reference order and holdout drafts when a large dataset's card unmounts", async () => {
    const onReferencesChange = vi.fn();
    const members = [target, ...Array.from({ length: 100 }, (_, index) => image(`member-${index}`))];
    await act(async () => root.render(<Harness members={members} allowHoldout referenceCap={10}
      initial={{ target: ["ref-a", "ref-b", "ref-c"] }} onReferencesChange={onReferencesChange} />));
    await act(async () => button("Move Image 1 later").click());
    // SW-7468: Holdout is set in the Training extras tab; the draft lives with the owner, so it
    // survives leaving the tab and the grid's windowing.
    const tab = (label) => [...container.querySelectorAll('[role="tab"]')].find((node) => node.textContent === label);
    await act(async () => tab("Training extras").click());
    await act(async () => [...container.querySelectorAll(".dataset-extras-toggle")].find((node) => node.textContent === "Holdout · Iris").click());
    const holdout = () => container.querySelector('input[aria-label="Holdout for target.png"]');
    await act(async () => holdout().click());
    expect(holdout().checked).toBe(true);
    await act(async () => tab("Images & captions").click());
    const viewport = container.querySelector(".training-caption-window");
    const scroll = async (top) => act(async () => {
      viewport.scrollTop = top;
      viewport.dispatchEvent(new Event("scroll", { bubbles: true }));
    });
    await scroll(352 * 50);
    expect(container.querySelector('textarea[aria-label="Caption for target.png"]')).toBeNull();
    await scroll(0);
    await act(async () => button("Remove Image 1").click());
    expect(onReferencesChange).toHaveBeenLastCalledWith("target", ["ref-a", "ref-c"]);
    await act(async () => tab("Training extras").click());
    expect(holdout().checked).toBe(true);
  });

  it("disables Add at the model's reference cap", async () => {
    await act(async () =>
      root.render(<Harness initial={{ target: ["ref-a", "ref-b", "ref-c"] }} referenceCap={3} />),
    );
    expect(button("Add references to target.png").disabled).toBe(true);
    expect(container.textContent).toContain("3 / 3");

    await act(async () => root.render(<Harness initial={{ target: ["ref-a"] }} key="one-reference" referenceCap={3} />));
    expect(button("Add references to target.png").disabled).toBe(false);
  });

  it("hides every edit-pair affordance when no trainable target takes references", async () => {
    await act(async () => root.render(<Harness initial={{}} referenceCap={0} editPairsMode />));
    expect(container.querySelector(".training-edit-refs")).toBeNull();
    expect((await openMenu(container, "Tools")).has("Edit pairs")).toBe(false);
  });

  // Edit pairs is an on/off entry in Tools ▾ (SW-7467): checked while the rails show, locked on
  // (disabled) once a current member has references.
  it("ignores reference drafts left behind by items no longer in the dataset", async () => {
    // "gone" was removed from the selection but its draft lingers in the map.
    await act(async () => root.render(<Harness initial={{ gone: ["ref-a"] }} referenceCap={10} />));
    const toggle = (await openMenu(container, "Tools")).get("Edit pairs");
    expect(toggle.disabled).toBe(false);
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    expect(container.querySelector(".training-edit-refs")).toBeNull();
  });

  it("locks Edit pairs on while a current member has references", async () => {
    await act(async () => root.render(<Harness initial={{ target: ["ref-a"] }} referenceCap={10} />));
    const toggle = (await openMenu(container, "Tools")).get("Edit pairs");
    expect(toggle.disabled).toBe(true);
    expect(toggle.getAttribute("aria-checked")).toBe("true");
  });

  it("shows the rails only once edit pairs are turned on for a dataset without references", async () => {
    const setEditPairsMode = vi.fn();
    await act(async () => root.render(<Harness initial={{}} referenceCap={10} setEditPairsMode={setEditPairsMode} />));
    expect(container.querySelector(".training-edit-refs")).toBeNull();
    const toggle = (await openMenu(container, "Tools")).get("Edit pairs");
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    await click(toggle);
    expect(setEditPairsMode).toHaveBeenCalledWith(true);

    await act(async () => root.render(<Harness editPairsMode initial={{}} referenceCap={10} />));
    expect(container.querySelector(".training-edit-refs")).not.toBeNull();
    expect(container.textContent).toContain("0 / 10");
    expect((await openMenu(container, "Tools")).get("Edit pairs").getAttribute("aria-checked")).toBe("true");
  });

  // SW-7502: the reference picker reports itself to the help icon (Edit pairs).
  it("reports the reference picker to the help icon", async () => {
    const helpActions = testHelpActions();
    await act(async () => root.render(
      <HelpActionsContext.Provider value={helpActions}><Harness initial={{}} referenceCap={10} editPairsMode /></HelpActionsContext.Provider>,
    ));
    await act(async () => button("Add references to target.png").click());
    expect(helpIconTarget(helpActions, "advanced", "LibraryDataSets").anchor).toBe("edit-pairs");
  });
});

// SW-7467: the one-row header, the grouped toolbar, the health tiles that filter the grid, and the
// collapsed Dataset Doctor. Every control from the old panel is reached through its new place and
// keeps its handler and disabled rule.
describe("DatasetEditorPanel header, toolbar and health tiles (SW-7467)", () => {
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
  });

  const items = [
    { id: "item_a", assetId: "asset-a", caption: { text: "a" } },
    { id: "item_b", assetId: "asset-b" },
    { id: "item_c", assetId: "asset-c", caption: { text: "c" } },
    { id: "item_d", assetId: "asset-d", caption: { text: "d" } },
  ];
  // asset-d shares asset-a's filename; asset-b has no caption; asset-c and asset-d carry findings.
  const members = [
    { id: "asset-a", type: "image", displayName: "a.png", file: { path: "one/a.png" } },
    { id: "asset-b", type: "image", displayName: "b.png", file: { path: "one/b.png" } },
    { id: "asset-c", type: "image", displayName: "c.png", file: { path: "one/c.png" } },
    { id: "asset-d", type: "image", displayName: "a.png", file: { path: "two/a.png" } },
  ];
  const report = {
    gate: "needs_attention",
    itemCount: 4,
    counts: { info: 0, warn: 2, fatal: 1 },
    distributions: { blurVariance: { values: [1, 2, 3], threshold: 2, higherIsBetter: true } },
    items: [
      { itemId: "item_a", flags: [] },
      { itemId: "item_b", flags: [] },
      {
        itemId: "item_c",
        flags: [
          { check: "caption_alignment", severity: "warn", value: 0.1, threshold: 0.2 },
          { check: "near_duplicate", severity: "warn", value: 2, peers: ["item_d"] },
        ],
      },
      { itemId: "item_d", flags: [{ check: "near_duplicate", severity: "fatal", value: 2, peers: ["item_c"] }] },
    ],
  };
  const readinessByKey = new Map(report.items.map((entry, index) => [members[index].id, entry]));

  function populated({ withReport = true, holdout = false, ...overrides } = {}) {
    const { props } = makeSessions({ activeDataset: { id: "ds-1", name: "Kelsie", version: 3, projectId: "proj-1", items } });
    Object.assign(props.datasetSession, {
      memberAssets: members,
      health: { itemCount: 4, missingCaptions: 1, duplicateFilenames: 1, valid: true },
      onMoveDataset: vi.fn(),
      destinationWorkspaces: [{ id: "ws-b", name: "Workspace B" }],
      ...overrides,
    });
    props.captionSession.captionDraftById = { "asset-a": { text: "a" }, "asset-c": { text: "c" }, "asset-d": { text: "d" } };
    props.captionSession.selectedAssetIds = members.map((member) => member.id);
    if (holdout) {
      props.captionSession.holdoutById = { "asset-b": true, "asset-c": true };
      props.captionSession.onToggleHoldout = vi.fn();
    }
    props.config.imageAssets = members;
    props.config.characters = [{ id: "char-1", name: "Kelsie", type: "person" }];
    props.config.associatedCharacterId = "char-1";
    props.maskSession = { projectId: "proj-1", report: null, onGenerateMasks: vi.fn(), onUploadMask: vi.fn() };
    if (withReport) {
      props.doctorSession = { datasetDoctor: { report, loading: false }, readinessByKey, onToggleItemAck: vi.fn() };
    }
    return props;
  }

  const render = (props) => act(async () => root.render(<DatasetEditorPanel {...props} />));
  const cards = () => [...container.querySelectorAll(".training-caption-card")];
  const tile = (label) => [...container.querySelectorAll(".dataset-health-tile")]
    .find((node) => node.querySelector(".dataset-health-tile-label").textContent === label);
  const tileCount = (label) => Number(tile(label).querySelector(".dataset-health-tile-count").textContent);
  const menuItem = async (menu, label) => (await openMenu(container, menu)).get(label);

  it("puts the switcher in the breadcrumb and name, chip, meta and save state in one identity row", async () => {
    const props = populated();
    await render(props);

    const breadcrumb = container.querySelector('nav[aria-label="Breadcrumb"]');
    expect(breadcrumb.textContent).toContain("Data sets");
    await click(breadcrumb.querySelector('button[aria-label="Select dataset"]'));
    const create = [...breadcrumb.querySelectorAll(".compact-selector-item")].find((node) => node.textContent === "New dataset");
    await click(create);
    expect(props.datasetSession.startNewDataset).toHaveBeenCalledTimes(1);

    const row = container.querySelector(".dataset-identity-row");
    expect(row.querySelector('input[aria-label="Dataset name"]').value).toBe("Kelsie");
    expect(row.querySelector(".dataset-character-chip").textContent).toBe("Person · Kelsie");
    expect(row.querySelector(".dataset-meta").textContent).toContain("Image dataset · 4 images · Version 3");
    await click([...row.querySelectorAll(".dataset-meta button")].find((node) => node.textContent === "Training Studio"));
    expect(props.config.setActiveView).toHaveBeenCalledWith("Train");
    expect(row.querySelector(".dataset-status-pill").textContent).toBe("Saved");
    const save = [...row.querySelectorAll("button")].find((node) => node.textContent === "Save dataset");
    expect(save.disabled).toBe(true);

    props.datasetSession.dirty = true;
    props.datasetSession.canSave = true;
    props.datasetSession.saveValidity = { surfaced: [{ kind: "error", field: "items", message: "2 images are unavailable" }] };
    await render(props);
    expect(row.querySelector(".dataset-status-pill").textContent).toBe("Unsaved changes");
    await click([...row.querySelectorAll("button")].find((node) => node.textContent === "Discard"));
    expect(props.datasetSession.discardDraft).toHaveBeenCalledTimes(1);
    await click(save);
    expect(props.datasetSession.saveDataset).toHaveBeenCalledTimes(1);
    expect(row.querySelector('.dataset-identity-actions [aria-label="Dataset errors"]').textContent).toContain("2 images are unavailable");
  });

  it("holds Rename, Move to workspace, Refresh and Delete in the Dataset options menu", async () => {
    const props = populated();
    await render(props);
    expect([...(await openMenu(container, "Dataset options")).keys()])
      .toEqual(["Rename", "Move to workspace…", "Refresh from disk", "Delete dataset…"]);

    await chooseMenuItem(container, "Dataset options", "Rename");
    expect(document.activeElement).toBe(container.querySelector('input[aria-label="Dataset name"]'));

    await chooseMenuItem(container, "Dataset options", "Refresh from disk");
    expect(props.datasetSession.onRefreshDatasets).toHaveBeenCalledTimes(1);

    await chooseMenuItem(container, "Dataset options", "Move to workspace…");
    const dialog = document.body.querySelector('[role="dialog"][aria-labelledby="dataset-move-title"]');
    const moveButton = [...dialog.querySelectorAll("button")].find((node) => node.textContent === "Move dataset");
    expect(moveButton.disabled, "no destination chosen yet").toBe(true);
    await act(async () => setSelect(dialog.querySelector('select[aria-label="Destination workspace"]'), "ws-b"));
    expect(moveButton.disabled).toBe(false);
    await click(moveButton);
    expect(props.datasetSession.onMoveDataset).toHaveBeenCalledWith("ws-b");

    // A dirty draft locks the move inside the open dialog, as the inline control did.
    props.datasetSession.dirty = true;
    await render(props);
    expect(moveButton.disabled).toBe(true);
    expect(dialog.querySelector('select[aria-label="Destination workspace"]').disabled).toBe(true);
    await click([...dialog.querySelectorAll("button")].find((node) => node.textContent === "Cancel"));
    expect(document.body.querySelector('[aria-labelledby="dataset-move-title"]')).toBeNull();
  });

  it.each([
    ["dirty", { dirty: true }],
    ["saving", { savingDataset: true }],
    ["deleting", { deletingDataset: true }],
  ])("disables Move to workspace while %s", async (_state, overrides) => {
    await render(populated(overrides));
    expect((await menuItem("Dataset options", "Move to workspace…")).disabled).toBe(true);
  });

  it("locks the whole panel, Dataset options included, while a move runs", async () => {
    await render(populated({ movingDataset: true }));
    expect(container.querySelector('button[aria-label="Dataset options"]').matches(":disabled")).toBe(true);
  });

  it("disables Refresh while datasets reload and hides Move without a move handler", async () => {
    await render(populated({ loadingDatasets: true, onMoveDataset: undefined }));
    const items = await openMenu(container, "Dataset options");
    expect(items.get("Refreshing…").disabled).toBe(true);
    expect(items.has("Move to workspace…")).toBe(false);
  });

  it("opens the add dialog from the library or from files through Add images", async () => {
    const props = populated();
    await render(props);
    await chooseMenuItem(container, "Add images", "From the library…");
    expect(props.datasetSession.setAddDialogOpen).toHaveBeenLastCalledWith(true);
    props.captionSession.addDialogOpen = true;
    await render(props);
    const selectedTab = () => document.body.querySelector('.dataset-add-modal [role="tab"][aria-selected="true"]').textContent;
    expect(selectedTab()).toBe("Asset Library");

    props.captionSession.addDialogOpen = false;
    await render(props);
    await chooseMenuItem(container, "Add images", "From files (images + .txt/.json captions)…");
    expect(props.datasetSession.setAddDialogOpen).toHaveBeenCalledTimes(2);
    props.captionSession.addDialogOpen = true;
    await render(props);
    expect(selectedTab()).toBe("File");
  });

  it("keeps the Import Parquet shards rules: a name, and an empty dataset", async () => {
    const props = populated();
    await render(props);
    let parquet = await menuItem("Add images", "Import Parquet shards…");
    expect(parquet.disabled).toBe(true);
    expect(parquet.title).toBe("Parquet import currently requires an empty dataset");

    props.datasetSession.memberAssets = [];
    props.datasetSession.draftName = " ";
    await render(props);
    parquet = await menuItem("Add images", "Import Parquet shards…");
    expect(parquet.disabled).toBe(true);
    expect(parquet.title).toBe("Name the dataset before importing");

    props.datasetSession.draftName = "Kelsie";
    await render(props);
    parquet = await menuItem("Add images", "Import Parquet shards…");
    expect(parquet.disabled).toBe(false);
    expect(parquet.title).toBe("Import URL/caption rows from local Parquet shards");
    await click(parquet);
    expect(document.body.textContent).toContain("Import Parquet dataset");
  });

  it("captions all images, or only the caption-mismatch findings, through Caption", async () => {
    const props = populated();
    await render(props);
    expect(container.querySelector('button[aria-label="Caption"]').className).toContain("ai-action");
    await chooseMenuItem(container, "Caption", "Caption all images…");
    expect(props.datasetSession.setCaptionDialog).toHaveBeenLastCalledWith({ type: "all" });
    await chooseMenuItem(container, "Caption", "Re-caption mismatched images…");
    expect(props.datasetSession.setCaptionDialog).toHaveBeenLastCalledWith({ type: "flagged", itemIds: ["item_c"] });

    // The Doctor readout's own Re-caption action still runs the same flagged caption.
    props.datasetSession.setCaptionDialog.mockClear();
    await click(container.querySelector(".dataset-doctor-line-toggle"));
    await click([...container.querySelectorAll(".dataset-doctor-actions button")].find((node) => node.textContent.startsWith("Re-caption")));
    expect(props.datasetSession.setCaptionDialog).toHaveBeenCalledWith({ type: "flagged", itemIds: ["item_c"] });
    // SW-7471: both entry points name the caption-mismatch set, not the Flagged tile's findings.
    expect(container.querySelector(".dataset-doctor-actions").textContent).toContain("Re-caption 1 mismatched image");
  });

  it("disables Caption all without members and Re-caption mismatched without caption findings", async () => {
    await render(populated({ memberAssets: [], withReport: false }));
    const items = await openMenu(container, "Caption");
    expect(items.get("Caption all images…").disabled).toBe(true);
    expect(items.get("Re-caption mismatched images…").disabled).toBe(true);
    expect(items.get("Re-caption mismatched images…").title).toBe("No images have a caption that doesn't match the picture");
  });

  it.each([
    ["without a saved dataset", { activeDataset: null }],
    ["without members", { memberAssets: [] }],
    ["while saving", { savingDataset: true }],
  ])("disables Subject masks %s", async (_state, overrides) => {
    await render(populated(overrides));
    const masks = [...container.querySelectorAll(".dataset-toolbar button")].find((node) => node.textContent === "Subject masks");
    expect(masks.disabled).toBe(true);
  });

  it("hides Subject masks when masks cannot be generated", async () => {
    const props = populated();
    props.maskSession = {};
    await render(props);
    expect(container.querySelector(".dataset-toolbar").textContent).not.toContain("Subject masks");
  });

  it("creates a prompt batch and renames files in order through Tools", async () => {
    const props = populated();
    await render(props);
    const tools = await openMenu(container, "Tools");
    expect([...tools.keys()]).toEqual(["Create prompt batch from dataset…", "Rename files in order…"]);
    expect(tools.get("Create prompt batch from dataset…").title).toContain("Image Studio prompt batch");
    await click(tools.get("Create prompt batch from dataset…"));
    expect(document.body.querySelector('[data-testid="prompt-batch-dialog"]').textContent).toBe("ds-1");

    await chooseMenuItem(container, "Tools", "Rename files in order…");
    const dialog = document.body.querySelector('[aria-labelledby="dataset-rename-files-title"]');
    const prefix = [...dialog.querySelectorAll("label")].find((node) => node.textContent.startsWith("Name prefix")).querySelector("input");
    expect(prefix.value).toBe("item");
    await act(async () => setInput(prefix, "kelsie"));
    expect(props.datasetSession.setRenamePrefix).toHaveBeenCalledWith("kelsie");
    await click([...dialog.querySelectorAll("button")].find((node) => node.textContent === "Apply ordered names"));
    expect(props.datasetSession.applyOrderedNames).toHaveBeenCalledTimes(1);
    expect(document.body.querySelector('[aria-labelledby="dataset-rename-files-title"]'), "closes once applied").toBeNull();
  });

  it.each([
    ["without a saved dataset", { activeDataset: null }, ["Create prompt batch from dataset…", "Rename files in order…"]],
    ["without members", { memberAssets: [] }, ["Create prompt batch from dataset…", "Rename files in order…"]],
    ["while renaming", { renaming: true }, ["Renaming…"]],
  ])("disables the Tools actions %s", async (_state, overrides, disabledLabels) => {
    const props = populated(overrides);
    await render(props);
    const tools = await openMenu(container, "Tools");
    for (const label of disabledLabels) expect(tools.get(label).disabled).toBe(true);
    if (overrides.activeDataset === null) {
      expect(tools.get("Create prompt batch from dataset…").title).toBe("Save the dataset first");
    }
  });

  it("filters the grid by health tile, each count matching the cards shown", async () => {
    await render(populated({ holdout: true }));
    const group = container.querySelector('[role="group"][aria-label="Filter images"]');
    expect([...group.querySelectorAll(".dataset-health-tile-label")].map((node) => node.textContent))
      .toEqual(["All", "Missing caption", "Flagged", "Duplicate names", "Holdout"]);
    expect(tile("All").getAttribute("aria-pressed")).toBe("true");

    const expected = { All: 4, "Missing caption": 1, Flagged: 2, "Duplicate names": 2, Holdout: 2 };
    for (const [label, count] of Object.entries(expected)) {
      await click(tile(label));
      expect(tile(label).getAttribute("aria-pressed")).toBe("true");
      expect([...group.querySelectorAll('[aria-pressed="true"]')]).toHaveLength(1);
      expect(tileCount(label)).toBe(count);
      expect(cards(), label).toHaveLength(count);
    }
    expect(container.querySelector(".dataset-count").textContent).toContain("2 shown");
  });

  it("keeps the header's captioned count in step with the Missing caption tile (drafts, not saved captions)", async () => {
    // Saved health says 0 missing, but drafts show 3 of 4 captioned -> tile 1 missing, header 3 captioned.
    const props = populated({ health: { itemCount: 4, missingCaptions: 0, duplicateFilenames: 1, valid: true } });
    await render(props);
    expect(tileCount("Missing caption")).toBe(1);
    expect(container.querySelector(".dataset-count").textContent).toContain("4 images · 3 captioned");
    // Clearing draft captions moves both together even though saved health is unchanged.
    props.captionSession.captionDraftById = { "asset-a": { text: "a" } };
    await render(props);
    expect(tileCount("Missing caption")).toBe(3);
    expect(container.querySelector(".dataset-count").textContent).toContain("4 images · 1 captioned");
  });

  it("shows a failed move's error inside the Move dialog and hides it once the destination changes", async () => {
    const props = populated({ datasetError: "Dataset is in use", destinationWorkspaces: [{ id: "ws-b", name: "B" }, { id: "ws-c", name: "C" }] });
    props.datasetSession.onMoveDataset = vi.fn().mockResolvedValue("Dataset is in use");
    await render(props);
    await chooseMenuItem(container, "Dataset options", "Move to workspace…");
    const dialog = document.body.querySelector('[role="dialog"][aria-labelledby="dataset-move-title"]');
    expect(dialog.querySelector('[role="alert"]'), "stale error present at open stays hidden").toBeNull();
    await act(async () => setSelect(dialog.querySelector('select[aria-label="Destination workspace"]'), "ws-b"));
    await click([...dialog.querySelectorAll("button")].find((node) => node.textContent === "Move dataset"));
    expect(props.datasetSession.onMoveDataset).toHaveBeenCalledWith("ws-b");
    expect(dialog.querySelector('[role="alert"]').textContent).toBe("Dataset is in use");
    await act(async () => setSelect(dialog.querySelector('select[aria-label="Destination workspace"]'), "ws-c"));
    expect(dialog.querySelector('[role="alert"]')).toBeNull();
  });

  it("shows no error in the Move dialog after a declined confirm, even when the panel held one at open", async () => {
    const props = populated({ datasetError: "An older failure", destinationWorkspaces: [{ id: "ws-b", name: "B" }] });
    // A declined confirm (or a guarded no-op) resolves with no failure; the panel's error is untouched.
    props.datasetSession.onMoveDataset = vi.fn().mockResolvedValue(undefined);
    await render(props);
    await chooseMenuItem(container, "Dataset options", "Move to workspace…");
    const dialog = document.body.querySelector('[role="dialog"][aria-labelledby="dataset-move-title"]');
    await act(async () => setSelect(dialog.querySelector('select[aria-label="Destination workspace"]'), "ws-b"));
    await click([...dialog.querySelectorAll("button")].find((node) => node.textContent === "Move dataset"));
    expect(props.datasetSession.onMoveDataset).toHaveBeenCalledWith("ws-b");
    expect(dialog.querySelector('[role="alert"]'), "the panel's older error is not this dialog's").toBeNull();
  });

  it("shows Holdout only while the holdout toggle is available", async () => {
    await render(populated());
    expect(tile("Holdout")).toBeUndefined();
  });

  // SW-7471: dataset-owned items store unique generated paths, so two cards both reading
  // kolors-teahouse.png counted 0 duplicates.
  it("counts Duplicate names by the name each card shows, not its stored path", async () => {
    const owned = (id, path, displayName) => ({ id, type: "image", datasetOwned: true, displayName, file: { path } });
    await render(populated({
      memberAssets: [
        owned("asset-a", "training/datasets/ds-1/images/item_0010.png", "kolors-teahouse.png"),
        owned("asset-b", "training/datasets/ds-1/images/item_0011.png", "Kolors-Teahouse.png"),
        owned("asset-c", "training/datasets/ds-1/images/item_0012.png", "garden.png"),
      ],
    }));
    expect(tileCount("Duplicate names")).toBe(2);
    await click(tile("Duplicate names"));
    expect(cards().map((card) => card.querySelector(".training-caption-card-meta strong").textContent))
      .toEqual(["kolors-teahouse.png", "Kolors-Teahouse.png"]);
  });

  // SW-7471: an oklch mix of the warn amber with the grey border landed on hue ~176 — the selected
  // tile's teal. Needs-attention wears the warn token; only the active tile wears the accent.
  it("styles a needs-attention tile with the warn token, distinct from the accent-edged active tile", async () => {
    await render(populated());
    expect(tile("Missing caption").classList.contains("needs-attention")).toBe(true);
    expect(tile("All").classList.contains("needs-attention")).toBe(false);
    const css = readFileSync(join(process.cwd(), "src/styles.css"), "utf8");
    const rule = (selector) => css.match(new RegExp(`^${selector.replaceAll(/[.*+?^${}()|[\]\\]/g, String.raw`\$&`)}\\s*\\{([^}]*)\\}`, "m"))?.[1];
    const attention = rule(".dataset-health-tile.needs-attention");
    expect(attention).toMatch(/border-color:\s*var\(--warn\);/);
    expect(attention).not.toMatch(/accent|in oklch/);
    expect(rule(".dataset-health-tile.needs-attention .dataset-health-tile-count")).not.toMatch(/accent|in oklch/);
    expect(rule(".dataset-health-tile.active")).toMatch(/border-color:\s*var\(--accent\);/);
    expect(rule(".dataset-health-tile.active.needs-attention")).toMatch(/border-color:\s*var\(--accent\);[\s\S]*background:\s*var\(--accent-soft\);/);
  });

  // SW-7471: a video dataset's cover showed the deleted-asset marker; it shows the clip's own frame.
  // The cover comes from the summary's server-resolved coverPath through datasetCoverAsset, as
  // useDatasetDraft wires it, with no member to fall back on.
  it("shows a video dataset's cover as the first clip's frame", async () => {
    const coverPath = "training/datasets/ds-1/videos/walk.mp4";
    const summary = { id: "ds-1", name: "Kelsie", version: 3, modality: "video", itemCount: 1, coverPath };
    const props = populated({
      withReport: false,
      memberAssets: [],
      datasets: [summary],
      datasetThumbAsset: (dataset) => datasetCoverAsset(dataset, "proj-1"),
    });
    props.datasetSession.activeDataset = { ...props.datasetSession.activeDataset, modality: "video", coverPath };
    await render(props);
    const frames = () => [
      container.querySelector(".dataset-identity-thumb"),
      container.querySelector(".compact-selector-pill .compact-selector-thumb"),
    ];
    await click(container.querySelector('button[aria-label="Select dataset"]'));
    const option = [...container.querySelectorAll('[role="option"]')].find((node) => node.textContent.includes("Kelsie"));
    for (const thumb of [...frames(), option]) {
      expect(thumb.querySelector(".asset-thumb-missing, .asset-thumb-unavailable, img")).toBeNull();
      expect(thumb.querySelector("video").getAttribute("src")).toMatch(/\/projects\/proj-1\/files\/training\/datasets\/ds-1\/videos\/walk\.mp4#t=0\.001$/);
    }
  });

  it("keeps a caption editor mounted while it resolves the Missing filter", async () => {
    const props = populated();
    await render(props);
    await click(tile("Missing caption"));
    expect(cards()).toHaveLength(1);
    const editor = container.querySelector('textarea[aria-label="Caption for b.png"]');
    await act(async () => editor.focus());
    props.captionSession.captionDraftById = { ...props.captionSession.captionDraftById, "asset-b": { text: "b" } };
    await render(props);
    expect(tileCount("Missing caption")).toBe(0);
    expect(cards()).toHaveLength(1);
    expect(editor.isConnected).toBe(true);
    await act(async () => editor.blur());
    expect(cards()).toHaveLength(0);
    expect(container.textContent).toContain("Every image has a caption.");
  });

  it("collapses the Dataset Doctor to one summary line that expands to the readout, groups and distributions", async () => {
    await render(populated());
    const line = container.querySelector('[aria-label="Dataset Doctor summary"]');
    expect(line.textContent).toContain("2 of 4 ready");
    expect(line.textContent).toContain("1 blocking");
    expect(line.textContent).toContain("2 to review");
    const toggle = [...line.querySelectorAll("button")].find((node) => node.textContent === "Review findings");
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(container.querySelector(".dataset-doctor")).toBeNull();
    expect(container.querySelector('[aria-label="Near-duplicate groups"]')).toBeNull();

    await click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    const findings = container.querySelector(`#${toggle.getAttribute("aria-controls")}`);
    expect(findings.querySelector('.dataset-doctor[aria-label="Dataset Doctor"]')).not.toBeNull();
    expect(findings.querySelector('[aria-label="Near-duplicate groups"]')).not.toBeNull();
    expect(findings.querySelector(".dataset-doctor-advanced summary").textContent).toBe("Metric distributions (advanced)");

    await click(toggle);
    expect(container.querySelector(".dataset-doctor")).toBeNull();
  });

  // An image added since the report has no readiness entry until the dataset is saved and checked
  // again; it is not assessed, so the summary must not count it as ready.
  it("leaves an unsaved image the report never assessed out of the ready count", async () => {
    const added = { id: "asset-new", type: "image", displayName: "new.png", file: { path: "one/new.png" } };
    const props = populated({ memberAssets: [...members, added], health: { itemCount: 5, missingCaptions: 1, duplicateFilenames: 1, valid: true } });
    await render(props);
    const line = container.querySelector('[aria-label="Dataset Doctor summary"]');
    expect(line.textContent).toContain("2 of 5 ready");
  });

  it("says the Doctor is checking before its first report arrives", async () => {
    const props = populated({ withReport: false });
    props.doctorSession.datasetDoctor = { report: null, loading: true, progress: { checked: 1, total: 4 } };
    await render(props);
    const line = container.querySelector('[aria-label="Dataset Doctor summary"]');
    expect(line.textContent).toContain("Checking dataset… 1 of 4 images");
    expect(line.querySelector("button")).toBeNull();
  });

  it("gives a video dataset only Tools, with the MP4 and TXT download, and no Flagged tile", async () => {
    const props = populated({ withReport: false });
    props.datasetSession.activeDataset = { ...props.datasetSession.activeDataset, modality: "video" };
    await render(props);
    const toolbar = container.querySelector(".dataset-toolbar");
    expect([...toolbar.querySelectorAll('button[aria-haspopup="menu"]')].map((node) => node.getAttribute("aria-label"))).toEqual(["Tools"]);
    expect(toolbar.textContent).not.toContain("Subject masks");
    const tools = await openMenu(container, "Tools");
    expect([...tools.keys()]).toEqual(["Download MP4 and TXT"]);
    const download = tools.get("Download MP4 and TXT");
    expect(download.tagName).toBe("A");
    expect(download.getAttribute("href")).toContain("/projects/proj-1/training/datasets/ds-1/video-export");
    expect(download.hasAttribute("download")).toBe(true);

    expect(container.querySelector(".dataset-meta").textContent).toContain("Video dataset · 4 clips");
    expect([...container.querySelectorAll('[aria-label="Filter clips"] .dataset-health-tile-label')].map((node) => node.textContent))
      .toEqual(["All", "Missing caption", "Duplicate names"]);
    expect((await menuItem("Dataset options", "Delete dataset…")).title).toBe("Permanently delete this dataset and all its clips and captions");
    expect(container.querySelector('[aria-label="Dataset Doctor summary"]')).toBeNull();
  });

  // SW-7502: the help icon follows the Doctor readout, the tile filter and each dialog.
  it("reports the Doctor readout, the tile filter and each dialog to the help icon", async () => {
    const helpActions = testHelpActions();
    const target = () => helpIconTarget(helpActions, "advanced", "LibraryDataSets").anchor;
    const props = populated();
    await act(async () => root.render(
      <HelpActionsContext.Provider value={helpActions}><DatasetEditorPanel {...props} /></HelpActionsContext.Provider>,
    ));
    const doctorToggle = () => [...container.querySelector('[aria-label="Dataset Doctor summary"]').querySelectorAll("button")]
      .find((node) => node.textContent === "Review findings");
    await click(doctorToggle());
    expect(target()).toBe("dataset-doctor");
    await click(doctorToggle());
    expect(target()).toBe("images--captions");

    await click(tile("Missing caption"));
    expect(target()).toBe("caption-filters");
    await click(tile("All"));
    expect(target()).toBe("images--captions");

    const cancel = (title) => [...document.body.querySelector(`[aria-labelledby="${title}"]`).querySelectorAll("button")]
      .find((node) => node.textContent === "Cancel");
    await chooseMenuItem(container, "Tools", "Rename files in order\u2026");
    expect(target()).toBe("rename-files-in-order");
    await click(cancel("dataset-rename-files-title"));
    expect(target()).toBe("images--captions");

    await chooseMenuItem(container, "Dataset options", "Move to workspace\u2026");
    expect(target()).toBe("move-to-workspace");
    await click(cancel("dataset-move-title"));
    expect(target()).toBe("images--captions");

    await chooseMenuItem(container, "Tools", "Create prompt batch from dataset\u2026");
    expect(target()).toBe("create-prompt-batch-from-dataset");
  });
});

// SW-7468: the simplified card and the Training extras tab that took over its file controls.
describe("DatasetEditorPanel image card and Training extras tab (SW-7468)", () => {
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
  });

  const items = [
    { id: "item_a", assetId: "asset-a", displayName: "a.png", path: "images/a.png", caption: { text: "a", source: "auto" } },
    { id: "item_b", assetId: "asset-b", displayName: "b.png", path: "images/b.png" },
  ];
  const members = [
    { id: "asset-a", projectId: "proj-1", type: "image", displayName: "a.png", file: { path: "a.png" } },
    { id: "asset-b", projectId: "proj-1", type: "image", displayName: "b.png", file: { path: "b.png" } },
  ];

  function populated({ modality = "image" } = {}) {
    const activeDataset = { id: "ds-1", name: "Kelsie", version: 2, projectId: "proj-1", modality, items };
    const { props } = makeSessions({ activeDataset });
    const assets = modality === "video" ? members.map((member) => ({ ...member, type: "video" })) : members;
    props.datasetSession.memberAssets = assets;
    props.datasetSession.health = { itemCount: 2, missingCaptions: 1, duplicateFilenames: 0, valid: true };
    props.captionSession.captionDraftById = { "asset-a": { text: "a", source: "auto" } };
    props.captionSession.holdoutById = {};
    props.captionSession.onToggleHoldout = vi.fn();
    props.config.imageAssets = assets;
    props.config.onUploadPreparedBundle = vi.fn();
    props.config.onIrisSidecar = vi.fn();
    props.maskSession = { projectId: "proj-1", report: null, onGenerateMasks: vi.fn(), onUploadMask: vi.fn() };
    // A finding on asset-a: the card shows the thumbnail badge, never the finding's details.
    const entry = { itemId: "item_a", flags: [{ check: "blur", severity: "warn", value: 1, threshold: 2 }] };
    props.doctorSession = {
      datasetDoctor: { report: { gate: "needs_attention", itemCount: 2, counts: { info: 0, warn: 1, fatal: 0 }, items: [entry] }, loading: false },
      readinessByKey: new Map([["asset-a", entry]]),
      onToggleItemAck: vi.fn(),
    };
    return props;
  }

  const render = (props) => act(async () => root.render(<DatasetEditorPanel {...props} />));
  const cards = () => [...container.querySelectorAll(".training-caption-card")];
  const tab = (label) => [...container.querySelectorAll('[role="tab"]')].find((node) => node.textContent === label);

  it("gives an image card only the thumbnail, name, caption source, caption, and Re-caption and Remove icons", async () => {
    const props = populated();
    await render(props);
    const card = cards()[0];
    const thumb = card.querySelector(".training-caption-card-thumb");
    expect(thumb.getAttribute("aria-label")).toBe("Open a.png in the viewer");
    expect(card.querySelector(".training-caption-card-meta strong").textContent).toBe("a.png");
    expect(card.querySelector(".training-caption-source").textContent).toBe("Auto");
    expect(card.querySelector('textarea[aria-label="Caption for a.png"]').value).toBe("a");
    // No upload, holdout or file control, and no finding details (those live in the viewer).
    expect(card.querySelectorAll("input, label, select")).toHaveLength(0);
    expect(card.querySelector(".dataset-doctor-flags")).toBeNull();
    expect(card.querySelector(".dataset-doctor-badge")).not.toBeNull();
    expect(card.textContent).not.toMatch(/Holdout|LTX|Upload|mask/);

    const actions = card.querySelector(".training-caption-card-actions");
    expect(card.lastElementChild).toBe(actions);
    expect([...actions.querySelectorAll("button")].map((node) => [node.getAttribute("aria-label"), node.textContent]))
      .toEqual([["Re-caption a.png", ""], ["Remove a.png", ""]]);

    await click(thumb);
    expect(props.captionSession.onPreview).toHaveBeenCalledWith(members[0], members, expect.objectContaining({ datasetKey: expect.any(String) }));
    await click(actions.querySelector('[aria-label="Re-caption a.png"]'));
    expect(props.datasetSession.setCaptionDialog).toHaveBeenCalledWith({ type: "item", member: members[0] });
    await click(actions.querySelector('[aria-label="Remove a.png"]'));
    expect(props.datasetSession.removeUnavailableAsset).toHaveBeenCalledWith("asset-a");
  });

  it("shows the card's icon actions on hover and on keyboard focus", async () => {
    await render(populated());
    const card = cards()[0];
    const remove = card.querySelector('[aria-label="Remove a.png"]');
    await act(async () => remove.focus());
    expect(document.activeElement).toBe(remove);
    expect(card.matches(":focus-within")).toBe(true);

    // vitest never loads styles.css, so read the rules that reveal the actions.
    const css = readFileSync(join(process.cwd(), "src/styles.css"), "utf8");
    const rule = (selector) => css.match(new RegExp(`^${selector.replaceAll(/[.*+?^${}()|[\]\\]/g, String.raw`\$&`)}\\s*\\{([^}]*)\\}`, "m"))?.[1];
    expect(rule(".training-caption-card-actions")).toMatch(/opacity:\s*0;/);
    expect(rule(".training-caption-card:hover .training-caption-card-actions,\n.training-caption-card:focus-within .training-caption-card-actions"))
      .toMatch(/opacity:\s*1;/);
  });

  it("opens the viewer from a clip card's thumbnail and keeps only Remove", async () => {
    const props = populated({ modality: "video" });
    await render(props);
    const card = cards()[0];
    const thumb = card.querySelector("button.training-caption-card-thumb");
    expect(thumb.querySelector("video")).not.toBeNull();
    expect(thumb.querySelector("video").hasAttribute("controls")).toBe(false);
    await click(thumb);
    const clips = props.datasetSession.memberAssets;
    expect(props.captionSession.onPreview).toHaveBeenCalledWith(clips[0], clips, expect.objectContaining({ datasetKey: expect.any(String) }));
    expect([...card.querySelectorAll(".training-caption-card-actions button")].map((node) => node.getAttribute("aria-label")))
      .toEqual(["Remove a.png"]);
    expect(card.querySelectorAll("input, label")).toHaveLength(0);
  });

  it("replaces the Iris sidecar disclosure with a Training extras tab listing every item", async () => {
    const props = populated();
    await render(props);
    expect(container.querySelector("details.training-iris-options")).toBeNull();
    expect(container.textContent).not.toContain("Iris sidecars");
    expect(tab("Images & captions").getAttribute("aria-selected")).toBe("true");

    await click(tab("Training extras"));
    expect(tab("Training extras").getAttribute("aria-selected")).toBe("true");
    expect(cards()).toHaveLength(0);
    const table = container.querySelector('[role="tabpanel"] table[aria-label="Training extras"]');
    expect([...table.querySelectorAll(".dataset-extras-name")].map((node) => node.textContent)).toEqual(["a.png", "b.png"]);
    expect([...container.querySelectorAll(".dataset-extras-toggle")].map((node) => node.textContent)).toEqual([
      "Holdout · Iris", "Subject mask", "Depth map · Iris depth", "Valid mask · Iris depth",
      "Degraded input · Iris restoration", "LTX prepared bundle",
    ]);
    await click([...container.querySelectorAll(".dataset-extras-toggle")][0]);
    await click(container.querySelector('input[aria-label="Holdout for b.png"]'));
    expect(props.captionSession.onToggleHoldout).toHaveBeenCalledWith("asset-b", true);
  });

  it("moves between the results tabs with the arrow keys, Home and End, and names only mounted panels", async () => {
    await render(populated());
    const key = (node, name) => act(async () => {
      node.dispatchEvent(new KeyboardEvent("keydown", { key: name, bubbles: true, cancelable: true }));
    });
    const grid = tab("Images & captions");
    const extras = tab("Training extras");
    expect([grid.tabIndex, extras.tabIndex]).toEqual([0, -1]);
    // The extras panel is not mounted yet, so its tab names no panel.
    expect(grid.getAttribute("aria-controls")).toBe("dataset-results-grid");
    expect(extras.hasAttribute("aria-controls")).toBe(false);
    expect(document.getElementById(grid.getAttribute("aria-controls"))).not.toBeNull();

    grid.focus();
    await key(grid, "ArrowRight");
    expect(extras.getAttribute("aria-selected")).toBe("true");
    expect(document.activeElement).toBe(extras);
    expect([grid.tabIndex, extras.tabIndex]).toEqual([-1, 0]);
    // The grid panel unmounts; the extras panel stays mounted once visited.
    expect(grid.hasAttribute("aria-controls")).toBe(false);
    expect(document.getElementById(extras.getAttribute("aria-controls"))).not.toBeNull();

    await key(extras, "ArrowRight"); // wraps
    expect(document.activeElement).toBe(grid);
    expect(grid.getAttribute("aria-selected")).toBe("true");
    for (const id of [grid.getAttribute("aria-controls"), extras.getAttribute("aria-controls")]) {
      expect(document.getElementById(id)).not.toBeNull();
    }
    await key(grid, "ArrowLeft"); // wraps back
    expect(document.activeElement).toBe(extras);
    await key(extras, "Home");
    expect(document.activeElement).toBe(grid);
    await key(grid, "End");
    expect(document.activeElement).toBe(extras);
    expect(extras.getAttribute("aria-selected")).toBe("true");
  });

  it("keeps a bulk attach running and the turned-on columns on while the user looks at the grid", async () => {
    const props = populated();
    const pending = [];
    props.config.onIrisSidecar = vi.fn(() => new Promise((resolve) => pending.push(resolve)));
    await render(props);
    await click(tab("Training extras"));
    const toggle = (label) => [...container.querySelectorAll(".dataset-extras-toggle")].find((node) => node.textContent === label);
    await click(toggle("Valid mask · Iris depth"));
    await click([...container.querySelectorAll("button")].find((node) => node.textContent === "Depth maps…"));
    const input = document.body.querySelector('input[aria-label="Attach depth maps by filename"]');
    await act(async () => setFileInput(input, [new File(["a"], "a.npy"), new File(["b"], "b.npy")]));
    expect(props.config.onIrisSidecar).toHaveBeenCalledTimes(1);
    await click([...document.body.querySelectorAll('[role="dialog"] button')].find((node) => node.textContent === "Done"));

    await click(tab("Images & captions"));
    await act(async () => pending[0]({}));
    expect(props.config.onIrisSidecar).toHaveBeenCalledTimes(2);
    expect(props.config.onIrisSidecar.mock.calls.map(([item, kind]) => [item.id, kind])).toEqual([["item_a", "depth"], ["item_b", "depth"]]);
    await act(async () => pending[1]({}));

    await click(tab("Training extras"));
    expect(toggle("Valid mask · Iris depth").getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector("#dataset-results-extras").textContent).toContain("2 sidecar changes applied.");
  });

  it("shows the LTX column by default on a video dataset's Training extras tab", async () => {
    await render(populated({ modality: "video" }));
    await click(tab("Training extras"));
    expect([...container.querySelectorAll(".dataset-extras-table thead th")].map((node) => node.textContent))
      .toEqual(["Clip", "LTX prepared bundle"]);
    expect(container.querySelector('input[aria-label="Upload LTX prepared bundle for a.png"]').disabled).toBe(false);
  });
});

// SW-7502: the top-bar help icon follows the Data Sets sub-view: the results tab, the open
// dialog and, in the Add images dialog, its tab.
describe("DatasetEditorPanel help sub-views", () => {
  let container;
  let root;
  let helpActions;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    helpActions = testHelpActions();
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
  });

  const target = () => helpIconTarget(helpActions, "advanced", "LibraryDataSets");
  const render = (props) => act(async () => root.render(
    <HelpActionsContext.Provider value={helpActions}><DatasetEditorPanel {...props} /></HelpActionsContext.Provider>,
  ));

  it("opens the section for the results tab and the open dialog", async () => {
    const { props } = makeSessions();
    await render(props);
    expect(target()).toEqual({ topic: "data-sets", anchor: "images--captions" });

    await click([...container.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Training extras"));
    expect(target()).toEqual({ topic: "data-sets", anchor: "training-extras" });

    await chooseMenuItem(container, "Add images", "Import Parquet shards…");
    expect(target()).toEqual({ topic: "data-sets", anchor: "import-parquet-dataset" });
  });

  it("opens Help at the dialog's section from the dialog's own help button", async () => {
    const opened = [];
    helpActions.open = (...args) => opened.push({ args, target: target() });
    const { props } = makeSessions();
    props.captionSession.captionDialog = { type: "all" };
    await render(props);
    const button = document.body.querySelector('[role="dialog"] button[aria-label="Help for this dialog"]');
    expect(button.textContent).toBe("");
    await click(button);
    expect(opened).toEqual([{ args: [], target: { topic: "data-sets", anchor: "captioner" } }]);
  });

  it("opens the Add images dialog's tab and the Captioner", async () => {
    const { props } = makeSessions();
    props.captionSession.addDialogOpen = true;
    await render(props);
    expect(target()).toEqual({ topic: "data-sets", anchor: "file" });
    await click([...document.body.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Asset Library"));
    expect(target()).toEqual({ topic: "data-sets", anchor: "asset-library" });

    props.captionSession.addDialogOpen = false;
    props.captionSession.captionDialog = { type: "all" };
    await render(props);
    expect(target()).toEqual({ topic: "data-sets", anchor: "captioner" });
  });
});
