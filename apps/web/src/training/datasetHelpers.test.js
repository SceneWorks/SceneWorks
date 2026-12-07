import { describe, expect, it } from "vitest";

import { summarize } from "../validation/issues.js";
import { datasetCoverAsset } from "./datasetPaths.js";
import {
  appendReferences,
  assetDisplayName,
  captionDraftsFromDataset,
  captionSourceLabel,
  datasetOwnedAssets,
  datasetPickerAssets,
  datasetPayload,
  datasetReferenceAssets,
  datasetReferenceCap,
  datasetHealth,
  datasetSaveValidation,
  duplicateFilenameAssetIds,
  editPairDatasetIssues,
  isDatasetItemExtrasMerge,
  mergeDatasetItemExtras,
  preserveUneditedDatasetCaptions,
  referenceDraftsDiffer,
  referenceDraftsFromDataset,
  selectionAfterDuplicateRemoval,
  trainingTargetReferenceCap,
} from "./datasetHelpers.js";

// SW-7468: one label source for the caption card and the large viewer.
describe("captionSourceLabel", () => {
  it.each([
    ["manual", undefined, "Manual"],
    [undefined, undefined, "Manual"],
    ["imported", undefined, "Imported"],
    ["auto", undefined, "Auto"],
    ["auto", "subjectOnly", "Auto · subject only"],
    ["auto", "triggerOnly", "Auto · trigger words"],
  ])("labels source %s (mode %s) as %s", (source, mode, label) => {
    expect(captionSourceLabel(source, mode)).toBe(label);
  });
});

describe("duplicate filenames", () => {
  const image = (id, path) => ({ id, type: "image", file: { path } });
  const assets = [image("a", "one/Photo.png"), image("b", "two/photo.png"), image("c", "c.png"), image("d", "three/PHOTO.png")];

  it("names every member in a case-insensitive filename collision, not just the extras", () => {
    expect([...duplicateFilenameAssetIds(assets)].sort()).toEqual(["a", "b", "d"]);
    expect(duplicateFilenameAssetIds([image("x", "x.png")]).size).toBe(0);
  });

  it("agrees with the health count on what collides", () => {
    const health = datasetHealth({ activeDataset: null, imageAssets: assets, selectedAssetIds: assets.map((asset) => asset.id) });
    expect(health.duplicateFilenames).toBe(2);
  });

  // SW-7471: dataset-owned items and uploads store unique generated paths, but their display name is
  // the original file name the card shows, so that is what collides. A Library asset's display name
  // is a prompt excerpt, so it keeps its file name: repeated generations of one prompt are not
  // duplicate files.
  it("keys dataset-owned and uploaded items on their shown file name and Library assets on their file", () => {
    const dataset = {
      id: "ds",
      items: [
        { id: "i10", path: "images/item_0010.png", displayName: "kolors-teahouse.png" },
        { id: "i11", path: "images/item_0011.png", displayName: "Kolors-Teahouse.PNG" },
        { id: "i12", path: "images/item_0012.png", displayName: "garden.png" },
      ],
    };
    const owned = datasetOwnedAssets(dataset, "p", []);
    const upload = (id, path) => ({ id, type: "image", datasetOnly: true, displayName: "pond.png", file: { path } });
    const generation = (id, path) => ({ id, type: "image", displayName: "a misty teahouse at dawn… prompt #1", file: { path } });
    const uploads = [upload("up-1", "training/uploads/u1.png"), upload("up-2", "training/uploads/u2.png")];
    const library = [generation("lib-1", "assets/2026/gen_0001.png"), generation("lib-2", "assets/2026/gen_0002.png")];
    const members = [...owned, ...uploads, ...library];
    expect(owned.map(assetDisplayName)).toEqual(["kolors-teahouse.png", "Kolors-Teahouse.PNG", "garden.png"]);

    const ids = duplicateFilenameAssetIds(members);
    expect([...ids].sort()).toEqual([owned[0].id, owned[1].id, "up-1", "up-2"].sort());
    expect(ids.has("lib-1") || ids.has("lib-2")).toBe(false);
    const health = datasetHealth({ activeDataset: dataset, imageAssets: members, selectedAssetIds: members.map((asset) => asset.id) });
    expect(health.duplicateFilenames).toBe(2);
  });
});

// SW-7471: a video dataset's cover is a clip with no generated poster.
describe("datasetCoverAsset", () => {
  it("marks a video dataset's cover as a dataset-owned clip and keeps an image cover an image", () => {
    expect(datasetCoverAsset({ coverPath: "training/datasets/v/videos/a.mp4", modality: "video" }, "p")).toEqual({
      projectId: "p", type: "video", datasetOwned: true, file: { path: "training/datasets/v/videos/a.mp4", mimeType: "video/mp4" },
    });
    expect(datasetCoverAsset({ coverPath: "training/datasets/i/images/a.png", modality: "image" }, "p"))
      .toEqual({ projectId: "p", type: "image", file: { path: "training/datasets/i/images/a.png" } });
    expect(datasetCoverAsset({ modality: "video" }, "p")).toBeNull();
  });
});

describe("background caption results", () => {
  const manual = (text) => ({ text, source: "manual", triggerWords: [] });
  const generated = { text: "a portrait", source: "auto", triggerWords: ["person"], mode: "subjectOnly" };

  it("preserves generated captions when a stale draft only edits dataset metadata", () => {
    const baseline = { items: [{ id: "one", caption: manual("") }] };
    const payload = { name: "Renamed", items: [{ id: "one", displayName: "photo.png", caption: manual("") }] };
    expect(preserveUneditedDatasetCaptions(payload, baseline)).toEqual({
      ...payload,
      preserveCaptionItemIds: ["one"],
    });
    // A follow-up save in the same action must compare with the original render's baseline,
    // not treat its still-empty draft as a clear of captions returned by the first save.
    expect(preserveUneditedDatasetCaptions(payload, baseline).preserveCaptionItemIds).toEqual(["one"]);
  });

  it("keeps local caption edits, explicit clears, and newly added images", () => {
    const baseline = { items: [{ id: "one", caption: manual("") }, { id: "two", caption: generated }] };
    const payload = { items: [
      { id: "one", caption: manual("my edit") },
      { id: "two", caption: manual("") },
      { caption: manual("new image") },
    ] };
    expect(preserveUneditedDatasetCaptions(payload, baseline)).toEqual({ ...payload, preserveCaptionItemIds: [] });
  });
});

describe("caption mode round-trip (sc-24829)", () => {
  const selection = "dataset-item:ds1:item_1";
  const activeDataset = {
    id: "ds1",
    items: [{
      id: "item_1",
      path: "images/item_1.png",
      displayName: "one",
      caption: { text: "miraStyle, a red jacket", source: "auto", triggerWords: ["miraStyle"], mode: "subjectOnly" },
    }],
  };
  const assetsById = new Map([[selection, {
    id: selection,
    datasetOwned: true,
    displayName: "one",
    file: { path: "training/datasets/ds1/images/item_1.png" },
  }]]);
  const save = (captionDraftById) =>
    datasetPayload({ activeDataset, assetsById, captionDraftById, name: "Mira", selectedAssetIds: [selection] });

  it("keeps an auto caption's mode through the draft a save is built from", () => {
    const drafts = captionDraftsFromDataset(activeDataset);
    expect(drafts[selection]).toEqual({ text: "miraStyle, a red jacket", source: "auto", mode: "subjectOnly" });
    expect(save(drafts).items[0].caption).toEqual({
      text: "miraStyle, a red jacket",
      source: "auto",
      triggerWords: ["miraStyle"],
      mode: "subjectOnly",
    });
  });

  it("keeps the mode when no draft exists, and drops it once the caption is edited by hand", () => {
    expect(save({}).items[0].caption.mode).toBe("subjectOnly");
    const edited = save({ [selection]: { text: "my own words", source: "manual" } }).items[0].caption;
    expect(edited.source).toBe("manual");
    expect(edited.mode).toBeUndefined();
  });
});

it("preserves prepared bundle extras and stable item ids across dataset saves", () => {
  const activeDataset = {
    id: "ds1",
    items: [{
      id: "item_1",
      path: "images/item_1.png",
      displayName: "one",
      ltxPreparedBundlePath: "prepared/item_1.safetensors",
      ltxPreparedBundleSize: 1234,
      ltxPreparedBundleSha256: "a".repeat(64),
      futurePreparedMetadata: { revision: 2 },
      controlImagePath: "controls/item_1.png",
      caption: { text: "one", source: "manual", triggerWords: [] },
    }],
  };
  const selection = "dataset-item:ds1:item_1";
  const payload = datasetPayload({
    activeDataset,
    assetsById: new Map([[selection, {
      id: selection,
      datasetOwned: true,
      displayName: "one",
      file: { path: "training/datasets/ds1/images/item_1.png" },
    }]]),
    name: "Prepared",
    selectedAssetIds: [selection],
  });
  expect(payload.items[0]).toMatchObject({
    id: "item_1",
    ltxPreparedBundlePath: "prepared/item_1.safetensors",
    ltxPreparedBundleSize: 1234,
    ltxPreparedBundleSha256: "a".repeat(64),
    futurePreparedMetadata: { revision: 2 },
    controlImagePath: "controls/item_1.png",
  });
});

// sc-25685: per-item named captions. A saved item keeps its stored map; a fresh import carries the
// map parsed from its `.json` sidecar.
it("keeps a saved item's named captions and attaches an imported item's", () => {
  const activeDataset = {
    id: "ds1",
    items: [{ id: "item_1", assetId: "asset-a", caption: { text: "one" }, captions: { short: "one" } }],
  };
  const payload = datasetPayload({
    activeDataset,
    assetsById: new Map([
      ["asset-a", { id: "asset-a", displayName: "a" }],
      ["asset-b", { id: "asset-b", displayName: "b", datasetOnly: true, file: { path: "p/b.png" } }],
    ]),
    namedCaptionsById: { "asset-b": { tags: "x, y" } },
    name: "Named",
    selectedAssetIds: ["asset-a", "asset-b"],
  });
  expect(payload.items[0].captions).toEqual({ short: "one" });
  expect(payload.items[1].captions).toEqual({ tags: "x, y" });
});

it("adds no captions key to an item without named captions", () => {
  const payload = datasetPayload({
    activeDataset: null,
    assetsById: new Map([["asset-a", { id: "asset-a", displayName: "a" }]]),
    namedCaptionsById: { "asset-a": {} },
    name: "Plain",
    selectedAssetIds: ["asset-a"],
  });
  expect(payload.items[0]).not.toHaveProperty("captions");
});

describe("selectionAfterDuplicateRemoval (sc-6539 one-tap dedupe mapping)", () => {
  // Mix of catalog-backed items (selection key = assetId) and a dataset-owned item (no assetId, so the
  // key is the synthesized `dataset-item:<dsid>:<itemid>` — the case most at risk of a mapping miss).
  const dataset = {
    id: "ds1",
    items: [
      { id: "item_0001", assetId: "asset-a" },
      { id: "item_0002", assetId: "asset-b" },
      { id: "item_0003" },
    ],
  };
  const currentSelection = ["asset-a", "asset-b", "dataset-item:ds1:item_0003"];

  it("drops a catalog-backed duplicate by its asset-id key, keeping the rest", () => {
    const { nextSelection, removedCount } = selectionAfterDuplicateRemoval({
      dataset,
      currentSelection,
      removeIds: ["item_0002"],
    });
    expect(removedCount).toBe(1);
    expect(nextSelection).toEqual(["asset-a", "dataset-item:ds1:item_0003"]);
  });

  it("drops a dataset-owned (non-catalog) duplicate by its synthesized selection key", () => {
    const { nextSelection, removedCount } = selectionAfterDuplicateRemoval({
      dataset,
      currentSelection,
      removeIds: ["item_0003"],
    });
    expect(removedCount).toBe(1);
    expect(nextSelection).toEqual(["asset-a", "asset-b"]);
  });

  it("removes every planned duplicate at once", () => {
    const { nextSelection, removedCount } = selectionAfterDuplicateRemoval({
      dataset,
      currentSelection,
      removeIds: ["item_0001", "item_0002"],
    });
    expect(removedCount).toBe(2);
    expect(nextSelection).toEqual(["dataset-item:ds1:item_0003"]);
  });

  it("is a no-op when the planned ids are no longer in the dataset (stale report)", () => {
    const { nextSelection, removedCount } = selectionAfterDuplicateRemoval({
      dataset,
      currentSelection,
      removeIds: ["item_9999"],
    });
    expect(removedCount).toBe(0);
    expect(nextSelection).toEqual(currentSelection);
  });

  it("handles empty / missing inputs without throwing", () => {
    expect(selectionAfterDuplicateRemoval({})).toEqual({ nextSelection: [], removedCount: 0 });
    expect(
      selectionAfterDuplicateRemoval({ dataset, currentSelection, removeIds: [] }),
    ).toEqual({ nextSelection: currentSelection, removedCount: 0 });
  });
});

// The dataset-save gate in the app-wide vocabulary (epic 10644, sc-10648). A missing name
// is a silent requirement; an empty selection is valid so a Parquet import has a persisted
// destination. The one thing that earns a chip is a selected asset that went unavailable.
describe("datasetSaveValidation", () => {
  const whole = { name: "Kelsie", selectedAssetIds: ["a", "b"] };
  const kinds = (issues, field) => issues.filter((entry) => entry.field === field).map((entry) => entry.kind);

  it("passes a named, populated, healthy selection", () => {
    const summary = summarize(datasetSaveValidation(whole, { health: { disabledItems: 0 } }));
    expect(summary.ready).toBe(true);
    expect(summary.surfaced).toEqual([]);
  });

  it("requires a name, silently", () => {
    const issues = datasetSaveValidation({ ...whole, name: "  " }, { health: { disabledItems: 0 } });
    expect(kinds(issues, "datasetName")).toEqual(["requirement"]);
    expect(summarize(issues).surfaced).toEqual([]);
    expect(summarize(issues).ready).toBe(false);
  });

  it("allows a named empty dataset for Parquet import", () => {
    const issues = datasetSaveValidation({ ...whole, selectedAssetIds: [] }, { health: { disabledItems: 0 } });
    expect(kinds(issues, "assets")).toEqual([]);
    expect(summarize(issues).surfaced).toEqual([]);
    expect(summarize(issues).ready).toBe(true);
  });

  // The one improvement this migration buys: a dead Save that used to say nothing (the
  // health dot read "Add image assets", which is wrong when the set is full of bad ones).
  it("raises a surfaced error when the selection holds unavailable assets", () => {
    const summary = summarize(datasetSaveValidation(whole, { health: { disabledItems: 2 } }));
    expect(summary.ready).toBe(false);
    expect(summary.surfaced).toHaveLength(1);
    expect(summary.surfaced[0].kind).toBe("error");
    expect(summary.surfaced[0].message).toContain("2 unavailable images");
  });

  it("singularizes the unavailable-asset message", () => {
    const summary = summarize(datasetSaveValidation(whole, { health: { disabledItems: 1 } }));
    expect(summary.surfaced[0].message).toContain("1 unavailable image ");
    expect(summary.surfaced[0].message).toContain("it has been");
  });

  // A stale health count must not prevent creating a genuinely empty Parquet destination.
  it("ignores unavailable counts when the selection is empty", () => {
    const issues = datasetSaveValidation({ ...whole, selectedAssetIds: [] }, { health: { disabledItems: 5 } });
    expect(issues).toEqual([]);
  });

  it("tolerates a missing health context", () => {
    expect(() => datasetSaveValidation(whole)).not.toThrow();
    expect(summarize(datasetSaveValidation(whole)).ready).toBe(true);
  });
});

// sc-24161: instruction-edit pairs — ordered references round-trip through the save payload, the
// cap is the model's own reference limit, and the training gate mirrors the API's refusals.
describe("edit-pair dataset helpers (sc-24161)", () => {
  const editTarget = {
    id: "qwen_image_2_1_edit_lora",
    baseModel: "qwen_image_2_1",
    limits: { maxReferenceImages: 10 },
    ui: { label: "Qwen Image 2.1 Edit LoRA" },
  };
  const t2iTarget = { id: "qwen_image_2_1_lora", baseModel: "qwen_image_2_1", limits: {}, ui: { label: "Qwen Image 2.1 LoRA" } };
  const qwenModel = { id: "qwen_image_2_1", limits: { maxReferenceAssets: 10 } };

  it("keeps reference order through draft seeding and the save payload", () => {
    const dataset = {
      id: "ds1",
      items: [
        {
          id: "item_0001",
          assetId: "target",
          path: "images/item_0001.png",
          caption: { text: "swap the sky", source: "manual", triggerWords: [] },
          references: [
            { assetId: "ref-c", path: "images/refs/item_0001_ref1.png" },
            { path: "images/refs/item_0001_ref2.png", displayName: "upload.png" },
            { assetId: "ref-a", path: "images/refs/item_0001_ref3.png" },
          ],
        },
      ],
    };
    const catalog = [{ id: "target" }, { id: "ref-a" }, { id: "ref-c" }];
    const drafts = referenceDraftsFromDataset(dataset);
    expect(drafts).toEqual({ target: ["ref-c", "dataset-ref:ds1:item_0001:1", "ref-a"] });
    const owned = datasetReferenceAssets(dataset, "p1", catalog);
    expect(owned).toHaveLength(1);
    expect(owned[0]).toMatchObject({
      id: "dataset-ref:ds1:item_0001:1",
      datasetOwned: true,
      file: { path: "training/datasets/ds1/images/refs/item_0001_ref2.png" },
    });

    const assetsById = new Map(
      [...catalog.map((asset) => ({ ...asset, type: "image", displayName: `${asset.id}.png` })), ...owned].map((asset) => [
        asset.id,
        asset,
      ]),
    );
    // Reorder: the dataset-owned reference first.
    const reordered = { target: ["dataset-ref:ds1:item_0001:1", "ref-a", "ref-c"] };
    const payload = datasetPayload({
      activeDataset: dataset,
      assetsById,
      name: "Edits",
      selectedAssetIds: ["target"],
      referenceDraftById: reordered,
    });
    expect(payload.items[0].references).toEqual([
      { path: "training/datasets/ds1/images/refs/item_0001_ref2.png", displayName: "upload.png" },
      { assetId: "ref-a", displayName: "ref-a.png" },
      { assetId: "ref-c", displayName: "ref-c.png" },
    ]);
    expect(referenceDraftsDiffer(reordered, drafts, ["target"])).toBe(true);
    expect(referenceDraftsDiffer(drafts, drafts, ["target"])).toBe(false);

    // No drafts → no `references` key at all (plain items keep their exact payload shape), and a
    // stale stored list never rides along through the forward-compatible extras.
    const plain = datasetPayload({ activeDataset: dataset, assetsById, name: "Edits", selectedAssetIds: ["target"] });
    expect(plain.items[0]).not.toHaveProperty("references");
  });

  it("keeps every stored reference, in order, whatever the catalog held when the drafts were seeded", () => {
    const dataset = {
      id: "ds1",
      items: [
        {
          id: "item_0001",
          assetId: "target",
          path: "images/item_0001.png",
          references: [
            { assetId: "ref-c", path: "images/refs/item_0001_ref1.png" },
            { path: "images/refs/item_0001_ref2.png", displayName: "upload.png" },
            { assetId: "ref-a", path: "images/refs/item_0001_ref3.png" },
          ],
        },
      ],
    };
    const library = ["target", "ref-a", "ref-c"].map((id) => ({ id, type: "image", displayName: `${id}.png` }));
    // The studio's merge: catalog assets first, then the synthetic reference assets (first id wins).
    const save = (drafts, catalog) => {
      const assetsById = new Map(
        [...catalog, ...datasetReferenceAssets(dataset, "p1", catalog)].reverse().map((asset) => [asset.id, asset]),
      );
      return datasetPayload({
        activeDataset: dataset,
        assetsById,
        name: "Edits",
        selectedAssetIds: ["target"],
        referenceDraftById: drafts,
      }).items[0].references;
    };
    const stored = [
      { assetId: "ref-c", displayName: "ref-c.png" },
      { path: "training/datasets/ds1/images/refs/item_0001_ref2.png", displayName: "upload.png" },
      { assetId: "ref-a", displayName: "ref-a.png" },
    ];

    // Drafts are seeded once per dataset load — here before the catalog arrived. The keys must not
    // depend on it, so the references still resolve once it does.
    const drafts = referenceDraftsFromDataset(dataset);
    expect(drafts).toEqual({ target: ["ref-c", "dataset-ref:ds1:item_0001:1", "ref-a"] });
    expect(save(drafts, library)).toEqual(stored);

    // A library asset that disappears while the studio is mounted falls back to its stored file
    // under the same key: still three references, in the same order.
    expect(save(drafts, library.filter((asset) => asset.id !== "ref-a"))).toEqual([
      stored[0],
      stored[1],
      { path: "training/datasets/ds1/images/refs/item_0001_ref3.png", displayName: "item_0001_ref3.png" },
    ]);

    // A key nothing resolves is sent as-is — the server refuses it — never filtered away, which
    // would delete the stored file and renumber the references after it.
    expect(save({ target: ["ref-c", "gone", "ref-a"] }, library)).toEqual([
      stored[0],
      { assetId: "gone" },
      stored[2],
    ]);
  });

  it("takes the reference cap from the model and never exceeds the target contract", () => {
    expect(trainingTargetReferenceCap(editTarget, [qwenModel])).toBe(10);
    expect(trainingTargetReferenceCap(editTarget, [{ ...qwenModel, limits: { maxReferenceAssets: 4 } }])).toBe(4);
    // A model that declares nothing falls back to the target's own cap.
    expect(trainingTargetReferenceCap(editTarget, [])).toBe(10);
    expect(trainingTargetReferenceCap(t2iTarget, [qwenModel])).toBe(0);
    expect(datasetReferenceCap([t2iTarget, editTarget], [qwenModel])).toBe(10);
    expect(datasetReferenceCap([t2iTarget], [qwenModel])).toBe(0);
  });

  it("appends picks in order, de-duplicated, and stops at the cap", () => {
    expect(appendReferences(["a"], ["b", "a", "item", "c"], { cap: 3, itemId: "item" })).toEqual({
      next: ["a", "b", "c"],
      dropped: 0,
    });
    expect(appendReferences(["a", "b"], ["c", "d", "e"], { cap: 3 })).toEqual({ next: ["a", "b", "c"], dropped: 2 });
  });

  it("holds training with the API's reasons for a dataset that does not fit the target", () => {
    const item = (id, refCount, text = "do the edit") => ({
      id,
      displayName: `${id}.png`,
      caption: { text },
      references: Array.from({ length: refCount }, (_, index) => ({ path: `images/refs/${id}_${index}.png` })),
    });
    const messages = (dataset, target, cap) => editPairDatasetIssues(dataset, target, cap).map((entry) => entry.message);

    expect(messages({ items: [item("a", 2), item("b", 10)] }, editTarget, 10)).toEqual([]);
    expect(messages({ items: [item("a", 2)] }, t2iTarget, 0)[0]).toContain("rejects references");
    expect(messages({ items: [item("a", 1), item("b", 0)] }, editTarget, 10)[0]).toContain("needs a");
    expect(messages({ items: [item("a", 11)] }, editTarget, 10)[0]).toContain("limit of 10");
    expect(messages({ items: [item("a", 1, "  ")] }, editTarget, 10)[0]).toContain("instructions");
    expect(messages({ items: [item("a", 0)] }, t2iTarget, 0)).toEqual([]);
  });
});

describe("edit-pair control conflict (sc-24161 review)", () => {
  it("refuses an item that is both an edit pair and a control pair", () => {
    const target = { id: "edit", limits: { maxReferenceImages: 10 }, ui: { label: "Edit" } };
    const item = {
      id: "a",
      displayName: "a.png",
      caption: { text: "edit it" },
      references: [{ path: "images/refs/a_ref1.png" }],
    };
    expect(editPairDatasetIssues({ items: [item] }, target, 10)).toEqual([]);
    const messages = editPairDatasetIssues({ items: [{ ...item, controlImagePath: "controls/a.png" }] }, target, 10).map(
      (entry) => entry.message,
    );
    expect(messages).toHaveLength(1);
    expect(messages[0]).toContain("control inputs");
  });
});

it("saves video captions with the owned clip and provenance intact", () => {
  const selection = "dataset-item:ds-video:shot-one";
  const activeDataset = {
    id: "ds-video",
    modality: "video",
    items: [{
      id: "shot-one",
      path: "videos/shot-one.mp4",
      caption: { text: "First caption", source: "auto" },
      videoSource: { recordId: "shot-one", selectedRange: { startFrame: 0, endFrame: 9 } },
    }],
  };
  const asset = datasetOwnedAssets(activeDataset, "workspace")[0];
  expect(asset.type).toBe("video");
  expect(asset.file.mimeType).toBe("video/mp4");
  const saved = datasetPayload({
    activeDataset,
    assetsById: new Map([[selection, asset]]),
    captionDraftById: { [selection]: { text: "My motion caption", source: "manual" } },
    name: "Shots",
    selectedAssetIds: [selection],
  });
  expect(saved).toMatchObject({
    modality: "video",
    items: [{
      id: "shot-one", path: "training/datasets/ds-video/videos/shot-one.mp4",
      caption: { text: "My motion caption", source: "manual" },
      videoSource: activeDataset.items[0].videoSource,
    }],
  });
});

describe("dataset source files", () => {
  it("uses saved edited pixels with distinct keys for copies of the same library original", () => {
    const original = { id: "original", file: { path: "assets/original.png" } };
    const items = [{ id: "one", assetId: "original", path: "images/cropped.png", displayName: "Cropped" }];
    const first = datasetPickerAssets({ id: "first", items }, "p", [original])[0];
    const second = datasetPickerAssets({ id: "second", items }, "p", [original])[0];
    expect(first.id).not.toBe(second.id);
    expect(first).toMatchObject({ datasetOwned: true, projectId: "p", displayName: "Cropped", file: { path: "training/datasets/first/images/cropped.png" } });
    expect(datasetPickerAssets({ id: "legacy", items: [{ assetId: "original" }, { assetId: "missing" }] }, "p", [original])).toEqual([original]);
  });
});

// SW-7468 review: an immediate per-item extras answer changes only that item's extras and the version.
describe("mergeDatasetItemExtras", () => {
  const current = {
    id: "ds", version: 3, name: "Set",
    items: [
      { id: "a", caption: { text: "a" }, ltxPreparedBundlePath: "prepared/a.safetensors", ltxPreparedBundleSize: 9 },
      { id: "b", caption: { text: "b" } },
    ],
  };
  it("folds in that item's extras fields and the version, leaving everything else", () => {
    const answered = {
      id: "ds", version: 5, name: "Renamed on server",
      items: [{ id: "a", caption: { text: "server" }, irisDepth: { path: "sidecars/a.depth.npy" } }, { id: "b", caption: { text: "server b" } }],
    };
    const merged = mergeDatasetItemExtras(current, answered, "a");
    expect(merged).toEqual({
      id: "ds", version: 5, name: "Set",
      items: [{ id: "a", caption: { text: "a" }, irisDepth: { path: "sidecars/a.depth.npy" } }, current.items[1]],
    });
    expect(merged.items[1]).toBe(current.items[1]);
    expect(isDatasetItemExtrasMerge(merged)).toBe(true);
    expect(isDatasetItemExtrasMerge(current)).toBe(false);
  });
  it("ignores an answer for another dataset or an item the editor no longer has", () => {
    expect(mergeDatasetItemExtras(current, { id: "other", version: 9, items: [{ id: "a" }] }, "a")).toBe(current);
    expect(mergeDatasetItemExtras(current, { id: "ds", version: 9, items: [{ id: "z" }] }, "z")).toBe(current);
    expect(mergeDatasetItemExtras(null, { id: "ds", items: [] }, "a")).toBeNull();
  });
});
