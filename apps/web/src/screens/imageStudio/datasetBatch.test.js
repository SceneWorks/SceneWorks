import { beforeEach, expect, it, vi } from "vitest";
import { apiFetch } from "../../api.js";
import { assetsApi } from "../../api/assetsResources.js";
import { importDatasetBatchImage } from "./datasetBatch.js";

vi.mock("../../api.js", () => ({ apiFetch: vi.fn() }));
vi.mock("../../api/assetsResources.js", () => ({ assetsApi: { list: vi.fn() } }));
beforeEach(() => vi.clearAllMocks());

it("imports the stored dataset file with auth, abort, exact bytes and dataset provenance", async () => {
  const blob = new Blob(["saved cropped image"], { type: "image/png" });
  vi.mocked(apiFetch).mockResolvedValue(blob);
  const asset = { id: "imported", file: { width: 1000, height: 1500 } };
  vi.mocked(assetsApi.list).mockResolvedValue(asset);
  const signal = new AbortController().signal;
  expect(await importDatasetBatchImage({ projectId: "p/1", datasetId: "ds", item: { id: "i1", path: "images/my photo.png", assetId: "outdated-original" }, token: "secret", signal })).toEqual(asset);
  expect(apiFetch).toHaveBeenCalledWith("/api/v1/projects/p%2F1/files/training/datasets/ds/images/my%20photo.png", "secret", { responseType: "blob", signal });
  const [projectId, token, options] = vi.mocked(assetsApi.list).mock.calls[0];
  expect([projectId, token, options.method, options.signal]).toEqual(["p/1", "secret", "POST", signal]);
  expect(options.body.get("file").name).toBe("my photo.png");
  expect(options.body.get("file").type).toBe("image/png");
  const content = await new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.readAsText(options.body.get("file"));
  });
  expect(content).toBe("saved cropped image");
  expect(JSON.parse(options.body.get("provenance"))).toEqual({ datasetId: "ds", datasetItemId: "i1" });
});

it("does not import if the dataset file cannot be read", async () => {
  vi.mocked(apiFetch).mockRejectedValueOnce(new Error("Missing file"));
  await expect(importDatasetBatchImage({ projectId: "p", datasetId: "ds", item: { id: "i", path: "gone.png" } })).rejects.toThrow("Missing file");
  expect(assetsApi.list).not.toHaveBeenCalled();
});
