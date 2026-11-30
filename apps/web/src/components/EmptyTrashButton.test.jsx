import React, { act, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EmptyTrashButton } from "./assetPanels.jsx";
import { ConfirmHost } from "../appConfirm.jsx";
import { useAssetActions } from "../hooks/useAssetActions.js";
import { assetsApi } from "../api/assetsResources.js";
import { ApiError } from "../api.js";
import { deferred } from "../testUtils/async.js";

const initialAssets = ["a", "b", "c"].map((id) => ({ id, projectId: "p", status: { trashed: true } }));

function Harness() {
  const [assets, setAssets] = useState(initialAssets);
  const [error, setError] = useState("");
  const [selectedId, setSelectedAssetId] = useState("a");
  const purgeAssetRef = useRef(null);
  const { purgeAsset } = useAssetActions({ setAssets, setError, setSelectedAssetId, purgeAssetRef });
  return <>
    <EmptyTrashButton assets={assets} purgeAsset={purgeAsset} />
    <output>{assets.map((asset) => asset.id).join(",")}</output>
    <span data-selected>{selectedId}</span>
    {error ? <span role="alert">{error}</span> : null}
    <ConfirmHost />
  </>;
}

describe("Empty Trash with real confirmation and asset actions", () => {
  let root;
  let container;
  const button = () => container.querySelector("button");
  const confirm = async () => {
    await act(async () => {
      [...document.querySelectorAll('[role="dialog"] button')]
        .find((item) => item.textContent === "Delete permanently").click();
    });
  };
  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
    await act(async () => root.render(<Harness />));
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
  });

  it("prevents repeated clicks and shows completed/total while sequential purges run", async () => {
    const first = deferred();
    const second = deferred();
    const purge = vi.spyOn(assetsApi, "purge")
      .mockImplementationOnce(() => first.promise)
      .mockImplementationOnce(() => second.promise)
      .mockResolvedValue({ status: "purged" });
    await act(async () => { button().click(); button().click(); });
    expect(button().disabled).toBe(true);
    expect(document.querySelectorAll('[role="dialog"]')).toHaveLength(1);
    expect(purge).not.toHaveBeenCalled();
    await confirm();
    expect(button().textContent).toBe("Emptying Trash (0/3)");
    await act(async () => button().click());
    expect(purge).toHaveBeenCalledTimes(1);
    await act(async () => first.resolve({ status: "purged" }));
    expect(button().textContent).toBe("Emptying Trash (1/3)");
    expect(purge).toHaveBeenCalledTimes(2);
    await act(async () => second.resolve({ status: "purged" }));
    expect(purge).toHaveBeenCalledTimes(3);
    expect(button().textContent).toBe("Empty Trash (0)");
    expect(button().disabled).toBe(true);
  });

  it("removes already-purged entries and continues the batch", async () => {
    const purge = vi.spyOn(assetsApi, "purge")
      .mockRejectedValueOnce(new ApiError("Asset not found", { status: 404, detail: "Asset not found" }))
      .mockResolvedValue({ status: "purged" });
    await act(async () => button().click());
    await confirm();
    expect(purge).toHaveBeenCalledTimes(3);
    expect(container.querySelector("output").textContent).toBe("");
    expect(container.querySelector("[data-selected]").textContent).toBe("");
    expect(container.querySelector('[role="alert"]')).toBeNull();
  });

  it.each([
    new ApiError("Project not found", { status: 404, detail: "Project not found" }),
    new ApiError("File is in use", { status: 500, detail: "File is in use" }),
  ])("stops on $message, preserves the error and permits retry", async (error) => {
    const purge = vi.spyOn(assetsApi, "purge").mockRejectedValueOnce(error).mockResolvedValue({ status: "purged" });
    await act(async () => button().click());
    await confirm();
    expect(purge).toHaveBeenCalledTimes(1);
    expect(container.querySelector("output").textContent).toBe("a,b,c");
    expect(container.querySelector('[role="alert"]').textContent).toBe(error.message);
    expect(button().disabled).toBe(false);
    await act(async () => button().click());
    await confirm();
    expect(purge).toHaveBeenCalledTimes(4);
    expect(container.querySelector("output").textContent).toBe("");
  });

  it("cancels the whole batch when permanent fallback is declined", async () => {
    const purge = vi.spyOn(assetsApi, "purge").mockResolvedValue({ status: "trash_unavailable" });
    const permanent = vi.spyOn(assetsApi, "purgePermanently");
    await act(async () => button().click());
    await confirm();
    expect(document.querySelector('[role="dialog"]').textContent).toContain("Move to trash failed");
    await act(async () => [...document.querySelectorAll('[role="dialog"] button')]
      .find((item) => item.textContent === "Cancel").click());
    expect(purge).toHaveBeenCalledTimes(1);
    expect(permanent).not.toHaveBeenCalled();
    expect(container.querySelector("output").textContent).toBe("a,b,c");
    expect(button().disabled).toBe(false);
  });
});
