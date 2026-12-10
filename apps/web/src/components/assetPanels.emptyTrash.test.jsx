// sc-12068: emptyTrash confirms a permanent purge through the shared desktop-safe
// appConfirm helper (a real in-app dialog) instead of the raw window.confirm, which
// silently no-ops inside the Tauri WebView. These tests mock appConfirm so they can
// control the user's choice and assert the guard fired with the destructive (danger)
// tone, and that nothing is purged when the confirm is declined.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { appConfirmMock } = vi.hoisted(() => ({ appConfirmMock: vi.fn(async () => true) }));
vi.mock("../appConfirm.jsx", () => ({
  appConfirm: appConfirmMock,
  useConfirm: () => appConfirmMock,
  ConfirmHost: () => null,
}));

import { emptyTrash } from "./assetPanels.jsx";

const trashed = (id) => ({ id, status: { trashed: true } });
const kept = (id) => ({ id, status: { trashed: false } });

describe("emptyTrash desktop-safe confirm (sc-12068)", () => {
  beforeEach(() => {
    appConfirmMock.mockClear();
    appConfirmMock.mockResolvedValue(true);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("confirms via appConfirm (danger tone) and purges every trashed item when accepted", async () => {
    const purgeAsset = vi.fn(async () => {});
    await emptyTrash([trashed("a"), trashed("b"), kept("c")], { purgeAsset });

    // The guard went through appConfirm — not the raw window.confirm.
    expect(appConfirmMock).toHaveBeenCalledTimes(1);
    expect(appConfirmMock.mock.calls[0][0]).toMatchObject({ tone: "danger" });
    expect(appConfirmMock.mock.calls[0][0].message).toContain("2 discarded items");

    // Only the trashed items are purged, in order; the kept one is untouched.
    expect(purgeAsset).toHaveBeenCalledTimes(2);
    expect(purgeAsset.mock.calls.map((call) => call[0].id)).toEqual(["a", "b"]);
  });

  it("purges nothing when the confirm is declined", async () => {
    appConfirmMock.mockResolvedValue(false);
    const purgeAsset = vi.fn(async () => {});
    await emptyTrash([trashed("a")], { purgeAsset });

    expect(appConfirmMock).toHaveBeenCalledTimes(1);
    expect(purgeAsset).not.toHaveBeenCalled();
  });

  it("uses the singular label for a single discarded item", async () => {
    const purgeAsset = vi.fn(async () => {});
    await emptyTrash([trashed("only")], { purgeAsset });

    expect(appConfirmMock.mock.calls[0][0].message).toContain("1 discarded item to");
  });

  it("never prompts when there is nothing trashed", async () => {
    const purgeAsset = vi.fn(async () => {});
    await emptyTrash([kept("c")], { purgeAsset });

    expect(appConfirmMock).not.toHaveBeenCalled();
    expect(purgeAsset).not.toHaveBeenCalled();
  });

  it("reports progress and stops when a purge fails or its fallback is cancelled", async () => {
    const purgeAsset = vi.fn().mockResolvedValueOnce(true).mockResolvedValueOnce(false);
    const progress = vi.fn();
    await emptyTrash([trashed("a"), trashed("b"), trashed("c")], { purgeAsset }, progress);

    expect(purgeAsset.mock.calls.map(([asset]) => asset.id)).toEqual(["a", "b"]);
    expect(progress.mock.calls).toEqual([[0, 3], [1, 3]]);
  });

  it("hands the whole trashed scope to the batch purge with progress when available", async () => {
    const purgeAsset = vi.fn(async () => true);
    const purgeAssets = vi.fn(async (_items, { onProgress }) => {
      onProgress(2, 2);
      return true;
    });
    const progress = vi.fn();
    await emptyTrash([trashed("a"), kept("c"), trashed("b")], { purgeAsset, purgeAssets }, progress);

    expect(appConfirmMock).toHaveBeenCalledTimes(1);
    expect(purgeAsset).not.toHaveBeenCalled();
    expect(purgeAssets).toHaveBeenCalledTimes(1);
    expect(purgeAssets.mock.calls[0][0].map((asset) => asset.id)).toEqual(["a", "b"]);
    expect(progress.mock.calls).toEqual([[0, 2], [2, 2]]);
  });

  it("batch-purges nothing when the confirm is declined", async () => {
    appConfirmMock.mockResolvedValue(false);
    const purgeAssets = vi.fn(async () => true);
    await emptyTrash([trashed("a")], { purgeAssets });

    expect(purgeAssets).not.toHaveBeenCalled();
  });
});
