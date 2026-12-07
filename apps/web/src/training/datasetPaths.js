// Stored dataset files are project-relative; shared by previews and generation inputs.
export function datasetItemProjectPath(dataset, item) {
  const path = String(item?.path ?? "").replaceAll("\\", "/");
  if (!dataset?.id || !path) return "";
  return `training/datasets/${dataset.id}/${path}`;
}

// The thumbnail asset for a dataset summary's server-resolved cover (its first item's project path).
// A video dataset's cover is a clip which, like every dataset-owned file, has no generated poster,
// so it is marked dataset-owned for AssetThumbnail to show the clip's own first frame (SW-7471).
export function datasetCoverAsset(dataset, projectId) {
  if (!dataset?.coverPath) return null;
  if (dataset.modality === "video") {
    return { projectId, type: "video", datasetOwned: true, file: { path: dataset.coverPath, mimeType: "video/mp4" } };
  }
  return { projectId, type: "image", file: { path: dataset.coverPath } };
}
