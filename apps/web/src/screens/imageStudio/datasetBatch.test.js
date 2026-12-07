import { beforeEach, expect, it, vi } from "vitest";
import { assetsApi } from "../../api/assetsResources.js";
import { datasetSourceAssetId, resolveDatasetBatchSource } from "./datasetBatch.js";

vi.mock("../../api/assetsResources.js", () => ({ assetsApi: { item: vi.fn(), list: vi.fn() } }));
beforeEach(() => vi.clearAllMocks());

it("names the dataset's own file, never the Library asset the item came from", () => {
  expect(datasetSourceAssetId("ds", { id: "i1", assetId: "outdated-original" })).toBe("dataset-item:ds:i1");
});

it("resolves the saved dataset item in place with auth and abort, without importing it", async () => {
  const asset = { id: "dataset-item:ds:i1", datasetOwned: true, file: { width: 1000, height: 1500 } };
  vi.mocked(assetsApi.item).mockResolvedValue(asset);
  const signal = new AbortController().signal;
  expect(await resolveDatasetBatchSource({ projectId: "p/1", datasetId: "ds", item: { id: "i1", assetId: "outdated-original" }, token: "secret", signal })).toEqual(asset);
  expect(assetsApi.item).toHaveBeenCalledWith("p/1", "dataset-item:ds:i1", "secret", { signal });
  expect(assetsApi.list).not.toHaveBeenCalled();
});

it("fails the item when the dataset file cannot be resolved", async () => {
  vi.mocked(assetsApi.item).mockRejectedValueOnce(new Error("Dataset source item not found"));
  await expect(resolveDatasetBatchSource({ projectId: "p", datasetId: "ds", item: { id: "gone" } })).rejects.toThrow("Dataset source item not found");
  vi.mocked(assetsApi.item).mockResolvedValueOnce({ id: "something-else" });
  await expect(resolveDatasetBatchSource({ projectId: "p", datasetId: "ds", item: { id: "i" } })).rejects.toThrow("Could not read the dataset image.");
});
