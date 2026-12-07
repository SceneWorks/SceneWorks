import { apiFetch } from "../../api.js";
import { assetsApi } from "../../api/assetsResources.js";
import { datasetItemProjectPath } from "../../training/datasetPaths.js";

// Read the saved dataset image, rather than its original Library asset: cropping and other
// dataset edits may have changed it. Keep the imported source for output lineage and replay.
export async function importDatasetBatchImage({ projectId, datasetId, item, token, signal }) {
  const path = datasetItemProjectPath({ id: datasetId }, item);
  if (!path) throw new Error("The dataset image has no saved file.");
  const encodedPath = path.split("/").map(encodeURIComponent).join("/");
  const blob = await apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/files/${encodedPath}`, token, {
    responseType: "blob", signal,
  });
  const body = new FormData();
  body.append("file", new File([blob], path.split("/").pop(), { type: blob.type }));
  body.append("provenance", JSON.stringify({ datasetId, datasetItemId: item.id }));
  const asset = await assetsApi.list(projectId, token, { method: "POST", body, signal });
  if (!asset?.id) throw new Error("Could not import the dataset image.");
  return asset.id;
}
