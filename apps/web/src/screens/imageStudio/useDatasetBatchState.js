import { useEffect, useState } from "react";

export function useDatasetBatchState({ enabled, projectId, datasets, loadDataset, savedId }) {
  const [datasetId, setDatasetId] = useState(savedId ?? "");
  const [result, setResult] = useState(null);
  const [revision, setRevision] = useState(0);
  const selected = datasets.find((dataset) => dataset.id === datasetId && (!dataset.modality || dataset.modality === "image"));
  const key = enabled && projectId && selected ? `${projectId}:${datasetId}:${selected.version ?? ""}:${revision}` : null;
  useEffect(() => {
    if (!key) return;
    let live = true;
    Promise.resolve().then(() => loadDataset(datasetId, projectId)).then((dataset) => {
      if (!dataset || dataset.id !== datasetId) throw new Error("Could not load the selected dataset.");
      if (live) setResult({ key, dataset });
    }).catch((error) => {
      if (live) setResult({ key, error: error?.message || "Could not load the dataset." });
    });
    return () => { live = false; };
  }, [key, datasetId, projectId, loadDataset]);
  const current = key && result?.key === key ? result : null;
  return {
    datasetId, setDatasetId,
    items: current?.dataset?.items ?? [],
    loading: Boolean(key && !current),
    error: current?.error ?? "",
    retry: () => setRevision((value) => value + 1),
  };
}
