import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Each row renders one thumbnail, so thumbnail renders per asset count row renders.
const thumbnailRenders = new Map();
vi.mock("../../components/assetMedia.jsx", () => ({
  AssetThumbnail: ({ asset }) => {
    thumbnailRenders.set(asset.id, (thumbnailRenders.get(asset.id) ?? 0) + 1);
    return <img alt="" />;
  },
}));

const { DatasetTrainingExtras } = await import("./DatasetTrainingExtras.jsx");

// SW-7468 review: a large set mounts a window of rows, and one cell's change re-renders one row.
describe("DatasetTrainingExtras windowing (SW-7468)", () => {
  let container;
  let root;
  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    thumbnailRenders.clear();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
  });

  const COUNT = 2000;
  const rows = Array.from({ length: COUNT }, (_, index) => ({
    id: `asset-${index}`, type: "image", displayName: `img-${index}.png`, file: { path: `img-${index}.png` },
  }));
  const savedItemBySelection = new Map(rows.map((row, index) => [row.id, { id: `i${index}`, displayName: row.displayName }]));
  savedItemBySelection.get("asset-3").split = "holdout";

  function Harness() {
    const [holdoutById, setHoldoutById] = React.useState({});
    const onToggleHoldout = React.useCallback((id, on) => setHoldoutById((current) => ({ ...current, [id]: on })), []);
    return (
      <DatasetTrainingExtras
        canToggleHoldout
        holdoutById={holdoutById}
        maskStatusByItemId={new Map()}
        onIrisSidecar={undefined}
        onToggleHoldout={onToggleHoldout}
        rows={rows}
        savedItemBySelection={savedItemBySelection}
      />
    );
  }
  const itemRows = () => [...container.querySelectorAll("tbody tr[data-extras-row]")];

  it("mounts only a window of rows, keeps the header and coverage row, and numbers rows for assistive tech", async () => {
    await act(async () => root.render(<Harness />));
    const table = container.querySelector("table");
    expect(itemRows().length).toBeGreaterThan(5);
    expect(itemRows().length).toBeLessThan(60);
    expect(table.getAttribute("aria-rowcount")).toBe(String(COUNT + 2));
    expect(container.querySelector("thead tr").getAttribute("aria-rowindex")).toBe("1");
    const coverage = container.querySelector(".dataset-extras-coverage");
    expect(coverage.getAttribute("aria-rowindex")).toBe("2");
    expect([...coverage.querySelectorAll("td")].map((cell) => cell.textContent)).toEqual([`1 / ${COUNT}`]);
    expect(itemRows()[0].getAttribute("aria-rowindex")).toBe("3");
    // A spacer stands in for the unmounted rows below, hidden from assistive tech.
    const spacer = container.querySelector("tbody tr.dataset-extras-spacer");
    expect(spacer.getAttribute("aria-hidden")).toBe("true");
    expect(container.querySelector(".dataset-extras-scroll").classList.contains("windowed")).toBe(true);
  });

  it("re-renders only the toggled row when one Holdout changes", async () => {
    await act(async () => root.render(<Harness />));
    const before = new Map(thumbnailRenders);
    await act(async () => container.querySelector('input[aria-label="Holdout for img-5.png"]').click());
    expect(container.querySelector('input[aria-label="Holdout for img-5.png"]').checked).toBe(true);
    expect(container.querySelector(".dataset-extras-coverage td").textContent).toBe(`2 / ${COUNT}`);
    const rerendered = [...thumbnailRenders].filter(([id, count]) => count !== before.get(id)).map(([id]) => id);
    expect(rerendered).toEqual(["asset-5"]);
  });

  it("Tab from the last mounted row mounts and focuses the next one", async () => {
    await act(async () => root.render(<Harness />));
    const last = itemRows().at(-1);
    const index = Number(last.dataset.extrasRow.replace("asset-", ""));
    const checkbox = last.querySelector('input[type="checkbox"]');
    checkbox.focus();
    await act(async () => {
      checkbox.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));
    });
    expect(document.activeElement.getAttribute("aria-label")).toBe(`Holdout for img-${index + 1}.png`);
    expect(document.activeElement.closest("tr").getAttribute("aria-rowindex")).toBe(String(index + 1 + 3));
  });
});
