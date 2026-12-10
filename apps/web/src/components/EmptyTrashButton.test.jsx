import React, { act, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EmptyTrashButton } from "./assetPanels.jsx";
import { ConfirmHost } from "../appConfirm.jsx";
import { useAssetActions } from "../hooks/useAssetActions.js";
import { PURGE_BATCH_SIZE } from "../hooks/assetPurge.js";
import { assetsApi } from "../api/assetsResources.js";
import { ApiError } from "../api.js";
import { deferred } from "../testUtils/async.js";

const trashedAssets = (ids) => ids.map((id) => ({ id, projectId: "p", status: { trashed: true } }));

function Harness({ initialAssets }) {
  const [assets, setAssets] = useState(initialAssets);
  const [error, setError] = useState("");
  const [selectedId, setSelectedAssetId] = useState(initialAssets[0]?.id ?? null);
  const purgeAssetRef = useRef(null);
  const { purgeAsset, purgeAssets } = useAssetActions({ setAssets, setError, setSelectedAssetId, purgeAssetRef });
  return <>
    <EmptyTrashButton assets={assets} purgeAsset={purgeAsset} purgeAssets={purgeAssets} />
    <output>{assets.map((asset) => asset.id).join(",")}</output>
    <span data-selected>{selectedId}</span>
    {error ? <span data-error role="alert">{error}</span> : null}
    <ConfirmHost />
  </>;
}

// Answer a batch request with `statusFor(id, permanent)` for every requested id.
const answer = (statusFor) => async (_projectId, _token, { body }) => {
  const { assetIds, permanent } = JSON.parse(body);
  return { results: assetIds.map((id) => ({ id, ...statusFor(id, permanent) })) };
};
const requests = (spy) => spy.mock.calls.map(([projectId, , { method, body }]) => ({ projectId, method, ...JSON.parse(body) }));

describe("Empty Trash with batch purges, real confirmation and asset actions", () => {
  let root;
  let container;
  const button = () => container.querySelector("button.empty-trash-button");
  const output = () => container.querySelector("output").textContent;
  const errorText = () => container.querySelector("[data-error]")?.textContent ?? null;
  const dialog = () => document.querySelector('[role="dialog"]');
  const choose = async (label) => {
    await act(async () => {
      [...document.querySelectorAll('[role="dialog"] button')]
        .find((item) => item.textContent === label).click();
    });
  };
  const render = async (ids) => {
    await act(async () => root.render(<Harness initialAssets={trashedAssets(ids)} />));
  };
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

  it("purges in chunks with one request each, prevents repeated clicks and shows progress", async () => {
    const ids = Array.from({ length: PURGE_BATCH_SIZE + 50 }, (_, index) => `asset_${index}`);
    await render(ids);
    const first = deferred();
    const single = vi.spyOn(assetsApi, "purge");
    const batch = vi.spyOn(assetsApi, "purgeBatch")
      .mockImplementationOnce(() => first.promise)
      .mockImplementation(answer(() => ({ status: "purged" })));
    await act(async () => { button().click(); button().click(); });
    expect(button().disabled).toBe(true);
    expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(1);
    await choose("Delete permanently");
    expect(button().textContent).toBe(`Emptying Trash (0/${ids.length})`);
    await act(async () => button().click());
    expect(batch).toHaveBeenCalledTimes(1);
    await act(async () => first.resolve({
      results: ids.slice(0, PURGE_BATCH_SIZE).map((id) => ({ id, status: "purged" })),
    }));
    expect(batch).toHaveBeenCalledTimes(2);
    expect(requests(batch).map((request) => [request.projectId, request.method, request.assetIds.length, request.permanent]))
      .toEqual([["p", "POST", PURGE_BATCH_SIZE, false], ["p", "POST", 50, false]]);
    expect(single).not.toHaveBeenCalled();
    expect(output()).toBe("");
    expect(container.querySelector("[data-selected]").textContent).toBe("");
    expect(button().textContent).toBe("Empty Trash (0)");
    expect(errorText()).toBeNull();
  });

  it("reports progress after each chunk", async () => {
    const ids = Array.from({ length: PURGE_BATCH_SIZE + 1 }, (_, index) => `asset_${index}`);
    await render(ids);
    const second = deferred();
    vi.spyOn(assetsApi, "purgeBatch")
      .mockImplementationOnce(answer(() => ({ status: "purged" })))
      .mockImplementationOnce(() => second.promise);
    await act(async () => button().click());
    await choose("Delete permanently");
    expect(button().textContent).toBe(`Emptying Trash (${PURGE_BATCH_SIZE}/${ids.length})`);
    expect(output()).toBe(ids[PURGE_BATCH_SIZE]);
    await act(async () => second.resolve({ results: [{ id: ids[PURGE_BATCH_SIZE], status: "purged" }] }));
    expect(output()).toBe("");
  });

  it("drops already-gone assets without an error", async () => {
    await render(["a", "b", "c"]);
    vi.spyOn(assetsApi, "purgeBatch").mockImplementation(answer((id) => ({ status: id === "a" ? "not_found" : "purged" })));
    await act(async () => button().click());
    await choose("Delete permanently");
    expect(output()).toBe("");
    expect(errorText()).toBeNull();
  });

  it("confirms the refused subset once and permanently purges only that subset", async () => {
    await render(["a", "b", "c"]);
    const batch = vi.spyOn(assetsApi, "purgeBatch").mockImplementation(answer((id, permanent) => (
      { status: !permanent && id !== "b" ? "trash_unavailable" : "purged" }
    )));
    await act(async () => button().click());
    await choose("Delete permanently");
    expect(dialog().textContent).toContain("Move to trash failed");
    expect(dialog().textContent).toContain("Cannot move 2 items to trash");
    expect(output()).toBe("a,c");
    await choose("Delete permanently");
    expect(requests(batch).map((request) => [request.assetIds, request.permanent]))
      .toEqual([[["a", "b", "c"], false], [["a", "c"], true]]);
    expect(output()).toBe("");
    expect(errorText()).toBeNull();
  });

  it("keeps the refused subset when the permanent fallback is declined", async () => {
    await render(["a", "b"]);
    const batch = vi.spyOn(assetsApi, "purgeBatch").mockImplementation(answer((id) => (
      { status: id === "a" ? "trash_unavailable" : "purged" }
    )));
    await act(async () => button().click());
    await choose("Delete permanently");
    expect(dialog().textContent).toContain("Cannot move to trash. Continue to permanently delete.");
    await choose("Cancel");
    expect(batch).toHaveBeenCalledTimes(1);
    expect(output()).toBe("a");
    expect(button().disabled).toBe(false);
  });

  it("reports assets that failed individually and purges the rest", async () => {
    await render(["a", "b", "c"]);
    vi.spyOn(assetsApi, "purgeBatch").mockImplementation(answer((id) => (
      id === "b" ? { status: "failed", detail: "File is in use" } : { status: "purged" }
    )));
    await act(async () => button().click());
    await choose("Delete permanently");
    expect(output()).toBe("b");
    expect(errorText()).toBe("File is in use");
    expect(button().disabled).toBe(false);
  });

  it.each([
    new ApiError("Project not found", { status: 404, detail: "Project not found" }),
    new ApiError("Database is locked", { status: 500, detail: "Database is locked" }),
  ])("stops on $message, preserves the error and permits retry", async (error) => {
    await render(["a", "b", "c"]);
    const batch = vi.spyOn(assetsApi, "purgeBatch")
      .mockRejectedValueOnce(error)
      .mockImplementation(answer(() => ({ status: "purged" })));
    await act(async () => button().click());
    await choose("Delete permanently");
    expect(batch).toHaveBeenCalledTimes(1);
    expect(output()).toBe("a,b,c");
    expect(errorText()).toBe(error.message);
    expect(button().disabled).toBe(false);
    await act(async () => button().click());
    await choose("Delete permanently");
    expect(batch).toHaveBeenCalledTimes(2);
    expect(output()).toBe("");
    expect(errorText()).toBeNull();
  });
});
