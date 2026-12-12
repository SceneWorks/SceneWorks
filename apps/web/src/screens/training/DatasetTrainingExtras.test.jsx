import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { datasetPayload } from "../../training/datasetHelpers.js";
import { setFileInput, setInput } from "../../testUtils/dom.js";
import { DatasetTrainingExtras } from "./DatasetTrainingExtras.jsx";

// SW-7468: the Training extras tab. Ports the Iris sidecar disclosure's tests (sc-25687 / sc-25688)
// to the table and covers the per-card Holdout, subject-mask and LTX controls it replaced.
describe("DatasetTrainingExtras (SW-7468)", () => {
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
    { id: "i1", displayName: "one.png", path: "images/one.png", irisDepth: { path: "sidecars/i1.depth.npy" } },
    { id: "i2", displayName: "two.png", path: "images/two.png" },
  ];
  const rows = [
    { id: "asset-1", type: "image", displayName: "one.png", file: { path: "one.png" } },
    { id: "asset-2", type: "image", displayName: "two.png", file: { path: "two.png" } },
  ];
  const savedItemBySelection = new Map([["asset-1", items[0]], ["asset-2", items[1]]]);

  function props(overrides = {}) {
    return {
      rows,
      savedItemBySelection,
      holdoutById: {},
      onToggleHoldout: vi.fn(),
      canToggleHoldout: true,
      maskStatusByItemId: new Map(),
      onUploadMask: vi.fn().mockResolvedValue({}),
      onMaskUploaded: vi.fn(),
      onUploadPreparedBundle: vi.fn().mockResolvedValue({}),
      onIrisSidecar: vi.fn().mockResolvedValue({}),
      ...overrides,
    };
  }
  const render = (value) => act(async () => root.render(<DatasetTrainingExtras {...value} />));
  const headers = () => [...container.querySelectorAll("thead th")].map((node) => node.textContent);
  const toggle = (label) => [...container.querySelectorAll(".dataset-extras-toggle")].find((node) => node.textContent === label);
  const button = (text) => [...document.body.querySelectorAll("button")].find((node) => node.textContent === text);
  const input = (label) => document.body.querySelector(`input[aria-label="${label}"]`);
  const pick = (element, files) => act(async () => {
    setFileInput(element, files);
    await Promise.resolve();
  });
  const showAll = async () => {
    for (const label of ["Holdout · Iris", "Subject mask", "Valid mask · Iris depth", "Degraded input · Iris restoration", "LTX prepared bundle"]) {
      if (toggle(label) && toggle(label).getAttribute("aria-pressed") !== "true") await act(async () => toggle(label).click());
    }
  };

  it("lists every item with all six columns and a coverage row once each is turned on", async () => {
    await render(props());
    // Only Depth map shows by itself: one item already has one.
    expect(headers()).toEqual(["Image", "Depth map"]);
    expect(toggle("Depth map · Iris depth").disabled).toBe(true);
    expect(toggle("Depth map · Iris depth").getAttribute("aria-pressed")).toBe("true");

    await showAll();
    expect(headers()).toEqual(["Image", "Holdout", "Subject mask", "Depth map", "Valid mask", "Degraded input", "LTX prepared bundle"]);
    const bodyRows = [...container.querySelectorAll("tbody tr")];
    expect(bodyRows.map((row) => (row.querySelector(".dataset-extras-name") ?? row.querySelector("th")).textContent))
      .toEqual(["Coverage", "one.png", "two.png"]);
    expect([...bodyRows[0].querySelectorAll("td")].map((cell) => cell.textContent)).toEqual(["0 / 2", "0 / 2", "1 / 2", "0 / 2", "0 / 2", "0 / 2"]);

    // A turned-on column with no data turns back off.
    await act(async () => toggle("LTX prepared bundle").click());
    expect(headers()).not.toContain("LTX prepared bundle");
  });

  it("bulk-attaches depth maps by filename with the depth value fields and reports unmatched files", async () => {
    const value = props();
    await render(value);
    expect(button("Depth maps…").disabled).toBe(false);
    await act(async () => button("Depth maps…").click());
    const dialog = document.body.querySelector('[role="dialog"]');
    expect(dialog.textContent).toContain("Attach depth maps by filename");

    const scale = [...dialog.querySelectorAll("label")].find((label) => label.textContent.startsWith("Depth scale"));
    await act(async () => setInput(scale.querySelector("input"), "0.001"));
    const files = [{ name: "two_depth.png" }, { name: "stray.npy" }];
    await pick(input("Attach depth maps by filename"), files);

    expect(value.onIrisSidecar).toHaveBeenCalledTimes(1);
    expect(value.onIrisSidecar).toHaveBeenCalledWith(items[1], "depth", files[0], { scale: "0.001" });
    expect(dialog.textContent).toContain("1 sidecar change applied. No item matched: stray.npy.");
  });

  it.each([
    ["mask", "Valid masks…", "Attach valid masks by filename", [{ name: "one_mask.png" }, { name: "two.npy" }]],
    ["degraded", "Degraded inputs…", "Attach degraded inputs by filename", [{ name: "one.jpg" }, { name: "two.webp" }]],
  ])("bulk-attaches %s files by filename with no depth fields", async (kind, opener, label, files) => {
    const value = props();
    await render(value);
    await act(async () => button(opener).click());
    expect(document.body.querySelector('[role="dialog"]').querySelectorAll('input[type="number"]')).toHaveLength(0);
    await pick(input(label), files);
    expect(value.onIrisSidecar.mock.calls).toEqual([
      [items[0], kind, files[0], undefined],
      [items[1], kind, files[1], undefined],
    ]);
  });

  it("attaches, replaces and removes one item's Iris files from its cells", async () => {
    const value = props();
    await render(value);
    await showAll();

    // Depth: the cell opens the depth dialog for that one item, with the value fields.
    await act(async () => container.querySelector("tbody tr:nth-child(3) td:nth-child(4) button").click());
    let dialog = document.body.querySelector('[role="dialog"]');
    expect(dialog.textContent).toContain("Depth map for two.png");
    await act(async () => setInput([...dialog.querySelectorAll("input")].find((node) => node.type === "number"), "0.5"));
    const depth = { name: "anything.png" };
    await pick(input("Depth map for two.png"), [depth]);
    expect(value.onIrisSidecar).toHaveBeenLastCalledWith(items[1], "depth", depth, { scale: "0.5" });
    await act(async () => button("Done").click());
    expect(document.body.querySelector('[role="dialog"]')).toBeNull();

    // An attached depth map shows its type with Replace and Remove.
    const depthCell = container.querySelector("tbody tr:nth-child(2) td:nth-child(4)");
    expect(depthCell.textContent).toContain(".npy");
    expect(depthCell.textContent).toContain("Replace");
    await act(async () => container.querySelector('button[aria-label="Remove depth map of one.png"]').click());
    expect(value.onIrisSidecar).toHaveBeenLastCalledWith(items[0], "depth", null, undefined);

    // Valid mask and degraded input attach straight from their cell.
    const mask = { name: "m.png" };
    await pick(input("Valid mask for one.png"), [mask]);
    expect(value.onIrisSidecar).toHaveBeenLastCalledWith(items[0], "mask", mask, undefined);
    const degraded = { name: "d.jpg" };
    await pick(input("Degraded input for two.png"), [degraded]);
    expect(value.onIrisSidecar).toHaveBeenLastCalledWith(items[1], "degraded", degraded, undefined);
    expect(container.textContent).toContain("1 sidecar change applied.");
  });

  it("reads and writes each extra through the same saved field and handler as before", async () => {
    const saved = [
      { ...items[0], split: "holdout", ltxPreparedBundlePath: "prepared/i1.safetensors", irisDepth: { path: "sidecars/i1.depth.npy", maskPath: "sidecars/i1.mask.png" } },
      { ...items[1], irisDegradedImage: "sidecars/i2.degraded.jpg" },
    ];
    const maskStatusByItemId = new Map([
      ["i1", { itemId: "i1", hasMask: true, empty: false, source: "upload" }],
      ["i2", { itemId: "i2", hasMask: true, empty: true, source: "auto" }],
    ]);
    function Harness({ onHoldouts, ...rest }) {
      const [holdoutById, setHoldoutById] = React.useState({});
      React.useEffect(() => onHoldouts(holdoutById), [holdoutById, onHoldouts]);
      return (
        <DatasetTrainingExtras
          {...rest}
          holdoutById={holdoutById}
          onToggleHoldout={(id, on) => setHoldoutById((current) => ({ ...current, [id]: on }))}
        />
      );
    }
    let holdouts = {};
    const value = props({ savedItemBySelection: new Map([["asset-1", saved[0]], ["asset-2", saved[1]]]), maskStatusByItemId });
    await act(async () => root.render(<Harness {...value} onHoldouts={(next) => { holdouts = next; }} />));

    // Every column shows by itself: each has data. Each cell reads the field the card/disclosure read.
    expect(headers()).toEqual(["Image", "Holdout", "Subject mask", "Depth map", "Valid mask", "Degraded input", "LTX prepared bundle"]);
    const [coverage, one, two] = container.querySelectorAll("tbody tr");
    expect([...coverage.querySelectorAll("td")].map((cell) => cell.textContent)).toEqual(["1 / 2", "2 / 2", "1 / 2", "1 / 2", "1 / 2", "1 / 2"]);
    expect(one.querySelector('input[aria-label="Holdout for one.png"]').checked).toBe(true); // split: "holdout"
    expect(one.querySelector("td:nth-child(3)").textContent).toContain("Uploaded");
    expect(two.querySelector("td:nth-child(3)").textContent).toContain("No subject in mask");
    expect(one.querySelector("td:nth-child(4)").textContent).toContain(".npy"); // irisDepth.path
    expect(one.querySelector("td:nth-child(5)").textContent).toContain(".png"); // irisDepth.maskPath
    expect(two.querySelector("td:nth-child(6)").textContent).toContain(".jpg"); // irisDegradedImage
    expect(one.querySelector("td:nth-child(7)").textContent).toContain("Prepared"); // ltxPreparedBundlePath

    // Holdout: the draft override saves as the item's `split`, exactly as the card's checkbox did.
    await act(async () => two.querySelector('input[aria-label="Holdout for two.png"]').click());
    expect(holdouts).toEqual({ "asset-2": true });
    const savedPayload = datasetPayload({
      activeDataset: { id: "ds", items: saved.map((item, index) => ({ ...item, assetId: rows[index].id })) },
      assetsById: new Map(rows.map((row) => [row.id, row])),
      holdoutById: holdouts,
      name: "Set",
      selectedAssetIds: rows.map((row) => row.id),
    });
    expect(savedPayload.items.map((item) => item.split)).toEqual(["holdout", "holdout"]);

    // Subject mask and LTX bundle go through the same upload handlers, with the member asset.
    const maskFile = { name: "mask.png" };
    await pick(input("Upload subject mask for two.png"), [maskFile]);
    expect(value.onUploadMask).toHaveBeenCalledWith(rows[1], maskFile);
    expect(value.onMaskUploaded).toHaveBeenCalledTimes(1);
    const bundle = { name: "bundle.safetensors" };
    await pick(input("Upload LTX prepared bundle for one.png"), [bundle]);
    expect(value.onUploadPreparedBundle).toHaveBeenCalledWith(rows[0], bundle);
    expect(input("Upload LTX prepared bundle for one.png").getAttribute("accept")).toBe(".safetensors,application/octet-stream");
    expect(input("Upload subject mask for two.png").getAttribute("accept")).toBe("image/png,image/jpeg,image/webp");
  });

  it("removes an LTX bundle and a subject mask from their cells and the coverage row follows", async () => {
    const both = items.map((item) => ({ ...item, ltxPreparedBundlePath: `prepared/${item.id}.safetensors` }));
    const masked = (ids) => new Map(ids.map((id) => [id, { itemId: id, hasMask: true, empty: false, source: "auto" }]));
    // The parent applies what the API answers: the dataset without the bundle, the report without the mask.
    function Harness(rest) {
      const [saved, setSaved] = React.useState(both);
      const [maskIds, setMaskIds] = React.useState(["i1", "i2"]);
      return (
        <DatasetTrainingExtras
          {...rest}
          maskStatusByItemId={masked(maskIds)}
          onRemoveMask={async (asset) => {
            await rest.onRemoveMask(asset);
            setMaskIds((ids) => ids.filter((id) => id !== savedItemBySelection.get(asset.id).id));
          }}
          onRemovePreparedBundle={async (asset) => {
            await rest.onRemovePreparedBundle(asset);
            setSaved((current) => current.map((item) => (
              item.id === savedItemBySelection.get(asset.id).id ? { ...item, ltxPreparedBundlePath: undefined } : item
            )));
          }}
          savedItemBySelection={new Map([["asset-1", saved[0]], ["asset-2", saved[1]]])}
        />
      );
    }
    const value = props({ onRemoveMask: vi.fn().mockResolvedValue({}), onRemovePreparedBundle: vi.fn().mockResolvedValue({}) });
    await act(async () => root.render(<Harness {...value} />));
    const coverage = () => [...container.querySelectorAll("tbody tr")[0].querySelectorAll("td")].map((cell) => cell.textContent);
    const remove = (label) => container.querySelector(`button[aria-label="${label}"]`);
    expect(headers()).toEqual(["Image", "Subject mask", "Depth map", "LTX prepared bundle"]);
    expect(coverage()).toEqual(["2 / 2", "1 / 2", "2 / 2"]);

    await act(async () => remove("Remove LTX prepared bundle of two.png").click());
    expect(value.onRemovePreparedBundle).toHaveBeenCalledWith(rows[1]);
    expect(coverage()).toEqual(["2 / 2", "1 / 2", "1 / 2"]);
    expect(remove("Remove LTX prepared bundle of two.png")).toBeNull();
    expect(input("Upload LTX prepared bundle for two.png")).not.toBeNull(); // the cell offers Attach… again

    await act(async () => remove("Remove subject mask of one.png").click());
    expect(value.onRemoveMask).toHaveBeenCalledWith(rows[0]);
    expect(coverage()).toEqual(["1 / 2", "1 / 2", "1 / 2"]);
    expect(remove("Remove subject mask of one.png")).toBeNull();
    expect(remove("Remove subject mask of two.png")).not.toBeNull();
  });

  it("keeps a column shown when its last extra is removed and focuses that cell's Attach button", async () => {
    // The parent applies what each API call answers, as TrainingStudio does.
    function Harness({ initial, ...rest }) {
      const [saved, setSaved] = React.useState(initial);
      const [holdoutById, setHoldoutById] = React.useState({});
      const byId = (asset) => savedItemBySelection.get(asset.id).id;
      // Stable, like TrainingStudio's: a new Iris handler means a new dataset and ends the batch.
      const { onIrisSidecar } = rest;
      const irisSidecar = React.useCallback(async (item, kind, file) => {
        await onIrisSidecar(item, kind, file);
        setSaved((current) => current.map((entry) => (entry.id === item.id ? { ...entry, irisDepth: undefined } : entry)));
      }, [onIrisSidecar]);
      return (
        <DatasetTrainingExtras
          {...rest}
          holdoutById={holdoutById}
          onIrisSidecar={irisSidecar}
          onRemovePreparedBundle={async (asset) => {
            await rest.onRemovePreparedBundle(asset);
            setSaved((current) => current.map((entry) => (entry.id === byId(asset) ? { ...entry, ltxPreparedBundlePath: undefined } : entry)));
          }}
          onToggleHoldout={(id, on) => setHoldoutById((current) => ({ ...current, [id]: on }))}
          savedItemBySelection={new Map([["asset-1", saved[0]], ["asset-2", saved[1]]])}
        />
      );
    }
    const initial = [
      { ...items[0], split: "holdout" },
      { ...items[1], ltxPreparedBundlePath: "prepared/i2.safetensors" },
    ];
    const value = props({ onRemovePreparedBundle: vi.fn().mockResolvedValue({}) });
    await act(async () => root.render(<Harness initial={initial} {...value} key="first" />));
    const all = ["Image", "Holdout", "Depth map", "LTX prepared bundle"];
    expect(headers()).toEqual(all);

    await act(async () => container.querySelector('button[aria-label="Remove LTX prepared bundle of two.png"]').click());
    expect(headers()).toEqual(all);
    expect(document.activeElement).toBe(container.querySelector('button[aria-label="Upload LTX prepared bundle for two.png"]'));
    expect(document.activeElement.className).toBe("dataset-extras-attach");

    await act(async () => container.querySelector('button[aria-label="Remove depth map of one.png"]').click());
    expect(headers()).toEqual(all);
    expect(document.activeElement.textContent).toBe("Attach…");
    expect(document.activeElement.closest("td").dataset.extrasCell).toBe("asset-1:depth");

    // Clearing the last holdout keeps the column (and its checkbox) where it was.
    await act(async () => container.querySelector('input[aria-label="Holdout for one.png"]').click());
    expect(headers()).toEqual(all);
    // A column with nothing in it can still be turned off by hand.
    await act(async () => toggle("LTX prepared bundle").click());
    expect(headers()).toEqual(["Image", "Holdout", "Depth map"]);

    // A fresh mount shows only the columns some item has.
    await act(async () => root.render(<Harness initial={[items[0], items[1]]} {...value} key="second" />));
    expect(headers()).toEqual(["Image", "Depth map"]);
  });

  it("labels a running removal Removing… and an upload Uploading…", async () => {
    let finish;
    const value = props({
      savedItemBySelection: new Map([["asset-1", { ...items[0], ltxPreparedBundlePath: "prepared/i1.safetensors" }], ["asset-2", items[1]]]),
      onRemovePreparedBundle: vi.fn(() => new Promise((resolve) => { finish = resolve; })),
      onUploadPreparedBundle: vi.fn(() => new Promise(() => {})),
    });
    await render(value);
    const cell = (name) => container.querySelector(`button[aria-label="Remove LTX prepared bundle of ${name}"], button[aria-label="Upload LTX prepared bundle for ${name}"]`).closest("td");
    await act(async () => container.querySelector('button[aria-label="Remove LTX prepared bundle of one.png"]').click());
    expect(cell("one.png").textContent).toContain("Removing…");
    expect(cell("one.png").textContent).not.toContain("Uploading…");
    await pick(input("Upload LTX prepared bundle for two.png"), [{ name: "b.safetensors" }]);
    expect(cell("two.png").textContent).toContain("Uploading…");
    await act(async () => finish({}));
    expect(cell("one.png").textContent).not.toContain("Removing…");
  });

  it("gives coverage cells no label of their own: the column headers name them", async () => {
    await render(props());
    const coverage = container.querySelector(".dataset-extras-coverage");
    expect([...coverage.querySelectorAll("td")].some((cell) => cell.hasAttribute("aria-label"))).toBe(false);
  });

  it("shows a removal's error in its own cell and waits for a save", async () => {
    const saved = [{ ...items[0], ltxPreparedBundlePath: "prepared/i1.safetensors" }, items[1]];
    const draft = { id: "asset-3", type: "image", displayName: "three.png", file: { path: "three.png" } };
    const value = props({
      rows: [...rows, draft],
      savedItemBySelection: new Map([["asset-1", saved[0]], ["asset-2", saved[1]]]),
      maskStatusByItemId: new Map([["i1", { itemId: "i1", hasMask: true, empty: false, source: "upload" }]]),
      onRemoveMask: vi.fn().mockRejectedValue(new Error("Training dataset item not found")),
      onRemovePreparedBundle: vi.fn().mockResolvedValue({}),
    });
    await render(value);
    await act(async () => container.querySelector('button[aria-label="Remove subject mask of one.png"]').click());
    const [, one, two] = container.querySelectorAll("tbody tr");
    expect(one.querySelector("td:nth-child(2) [role='alert']").textContent).toContain("Training dataset item not found");
    expect(two.querySelector('[role="alert"]')).toBeNull();
    expect(container.querySelector('button[aria-label="Remove LTX prepared bundle of one.png"]').disabled).toBe(false);

    // Without a remove handler (no saved dataset yet) the ✕ waits, as the Iris cells do.
    await render({ ...value, onRemoveMask: undefined, onRemovePreparedBundle: undefined });
    expect(container.querySelector('button[aria-label="Remove subject mask of one.png"]').disabled).toBe(true);
    expect(container.querySelector('button[aria-label="Remove LTX prepared bundle of one.png"]').disabled).toBe(true);
  });

  it("shows an upload's error in its own cell", async () => {
    const value = props({ onUploadMask: vi.fn().mockRejectedValue(new Error("Subject mask is 8x8 but the image is 16x8")) });
    await render(value);
    await act(async () => toggle("Subject mask").click());
    await pick(input("Upload subject mask for two.png"), [{ name: "mask.png" }]);
    const [, one, two] = container.querySelectorAll("tbody tr");
    expect(two.querySelector('[role="alert"]').textContent).toContain("8x8 but the image is 16x8");
    expect(one.querySelector('[role="alert"]')).toBeNull();
    expect(value.onMaskUploaded).not.toHaveBeenCalled();
  });

  it("keeps the old enable rules: unsaved items, no Iris handler, and no holdout outside Iris", async () => {
    const draft = { id: "asset-3", type: "image", displayName: "three.png", file: { path: "three.png" } };
    await render(props({ rows: [...rows, draft], canToggleHoldout: false, onIrisSidecar: undefined }));
    expect(toggle("Holdout · Iris")).toBeUndefined();
    await showAll();
    expect(input("Upload subject mask for three.png").disabled).toBe(true);
    expect(input("Upload LTX prepared bundle for three.png").disabled).toBe(true);
    expect(input("Upload LTX prepared bundle for one.png").disabled).toBe(false);
    // Without a saved dataset there is no Iris handler: every Iris control waits for a save.
    expect(input("Valid mask for one.png").disabled).toBe(true);
    expect(container.querySelector('button[aria-label="Remove depth map of one.png"]').disabled).toBe(true);
    expect(button("Depth maps…").disabled).toBe(true);
    expect(button("Depth maps…").title).toBe("Save the dataset first");
  });

  it("shows only the LTX column on a clip set, on by default", async () => {
    const clips = rows.map((row) => ({ ...row, type: "video" }));
    await render(props({ rows: clips, video: true }));
    expect([...container.querySelectorAll(".dataset-extras-toggle")].map((node) => node.textContent)).toEqual(["LTX prepared bundle"]);
    expect(headers()).toEqual(["Clip", "LTX prepared bundle"]);
    expect(container.querySelector(".dataset-extras-bulk")).toBeNull();
    await act(async () => toggle("LTX prepared bundle").click());
    expect(headers()).toEqual(["Clip"]);
    expect(container.textContent).toContain("Turn on an extra above to attach it.");
  });
});
