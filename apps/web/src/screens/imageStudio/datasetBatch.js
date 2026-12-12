import { assetsApi } from "../../api/assetsResources.js";

// The read-only asset ID for a saved dataset item. It always names the dataset's own file, never
// the Library asset the item was added from: cropping and other dataset edits may have changed it.
export const datasetSourceAssetId = (datasetId, item) => `dataset-item:${datasetId}:${item.id}`;

// Resolve a dataset item as an edit source where it lives, without copying it into Workspace
// Assets. The server's view carries the current file's measured dimensions and refuses a missing
// file before any job is queued; jobs then reference the item by the same ID for lineage and replay.
export async function resolveDatasetBatchSource({ projectId, datasetId, item, token, signal }) {
  const id = datasetSourceAssetId(datasetId, item);
  const asset = await assetsApi.item(projectId, id, token, { signal });
  if (asset?.id !== id) throw new Error("Could not read the dataset image.");
  return asset;
}
