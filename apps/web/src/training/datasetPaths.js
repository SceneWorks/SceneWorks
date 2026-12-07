// Stored dataset files are project-relative; shared by previews and generation inputs.
export function datasetItemProjectPath(dataset, item) {
  const path = String(item?.path ?? "").replaceAll("\\", "/");
  if (!dataset?.id || !path) return "";
  return `training/datasets/${dataset.id}/${path}`;
}
