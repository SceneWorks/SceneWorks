import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useAppStaticOptional } from "../context/AppContext.js";
import { trainingApi } from "../api/trainingResources.js";
import { projectFileBlob } from "../api/datasetPickerResources.js";
import { datasetPickerAssets } from "../training/datasetHelpers.js";

const EMPTY = [];

// Modal-owned demand: opening a Dataset tab must work on every route without making
// the training catalog resident, or fetching every dataset's items at app startup.
export function useDatasetPickerData({ enabled, assets, projectId: suppliedProjectId, importAsset: suppliedImport }) {
  const app = useAppStaticOptional();
  const projectId = suppliedProjectId ?? app?.activeProject?.id;
  const token = app?.token;
  const importAsset = suppliedImport ?? app?.importAsset;
  const scope = JSON.stringify([projectId, token]);
  const [catalog, setCatalog] = useState(null);
  const [details, setDetails] = useState(null);
  const [choice, setChoice] = useState(null);
  const [failure, setFailure] = useState(null);
  const [attempt, setAttempt] = useState(0);
  const operation = useRef(null);
  const imports = useRef(new Map());

  useLayoutEffect(() => {
    const controller = new AbortController();
    operation.current = controller;
    imports.current = new Map();
    return () => controller.abort();
  }, [scope]);

  const datasets = catalog?.scope === scope ? catalog.items : EMPTY;
  const records = details?.scope === scope ? details.records : null;
  const datasetId = choice?.scope === scope && datasets.some((dataset) => dataset.id === choice.id)
    ? choice.id : datasets[0]?.id ?? "";

  useEffect(() => {
    if (!enabled || !projectId) return;
    const controller = new AbortController();
    setFailure(null);
    trainingApi.datasets(projectId, token, { signal: controller.signal }).then((items) => {
      if (!controller.signal.aborted) setCatalog({ scope, items });
    }).catch((error) => {
      if (!controller.signal.aborted) setFailure({ scope, message: error.message });
    });
    return () => controller.abort();
  }, [enabled, projectId, token, scope, attempt]);

  useEffect(() => {
    if (!enabled || !projectId || !datasetId) return;
    const controller = new AbortController();
    setFailure(null);
    trainingApi.dataset(projectId, datasetId, token, { signal: controller.signal }).then((dataset) => {
      if (controller.signal.aborted) return;
      setDetails((current) => ({ scope, records: {
        ...(current?.scope === scope ? current.records : {}), [datasetId]: dataset,
      } }));
    }).catch((error) => {
      if (!controller.signal.aborted) setFailure({ scope, message: error.message });
    });
    return () => controller.abort();
  }, [enabled, projectId, token, scope, datasetId, attempt]);

  const datasetAssets = useMemo(
    () => datasetPickerAssets(records?.[datasetId], projectId, assets),
    [records, datasetId, projectId, assets],
  );
  const allAssets = useMemo(() => {
    const index = new Map(assets.map((asset) => [asset.id, asset]));
    for (const dataset of Object.values(records ?? {})) {
      for (const asset of datasetPickerAssets(dataset, projectId, assets)) index.set(asset.id, asset);
    }
    return [...index.values()];
  }, [assets, records, projectId]);

  async function readFile(asset, signal) {
    const blob = await projectFileBlob(projectId, asset.file.path, token, { signal });
    signal.throwIfAborted();
    const filename = asset.file.path.split("/").pop();
    return new File([blob], filename, { type: blob.type || asset.file.mimeType });
  }

  async function readSelection(ids) {
    const { signal } = operation.current;
    const index = new Map(allAssets.map((asset) => [asset.id, asset]));
    const files = [];
    const assetIds = [];
    for (const id of ids) {
      signal.throwIfAborted();
      const asset = index.get(id);
      if (asset?.datasetOwned) files.push(await readFile(asset, signal));
      else assetIds.push(id);
    }
    signal.throwIfAborted();
    return { files, assetIds };
  }

  async function resolveSelection(ids, { reuseSources = false } = {}) {
    const controller = operation.current;
    const imported = imports.current;
    const index = new Map(allAssets.map((asset) => [asset.id, asset]));
    const resolved = [];
    // Keep memory and upload concurrency bounded, including for video datasets. Only
    // confirmed dataset-owned files are copied; browsing and cancellation never import.
    for (const id of ids) {
      controller.signal.throwIfAborted();
      const asset = index.get(id);
      if (!asset?.datasetOwned) { resolved.push(id); continue; }
      // Image editing references the saved dataset file through the shared asset
      // lookup. Keep its stable dataset-item ID; only File Upload creates an upload.
      if (reuseSources) { resolved.push(id); continue; }
      if (!imported.has(id)) {
        if (!importAsset) throw new Error("Dataset asset import is unavailable in this context.");
        const file = await readFile(asset, controller.signal);
        const result = await importAsset(file, {
          select: false, throwOnError: true, signal: controller.signal,
        });
        controller.signal.throwIfAborted();
        if (!result?.id) throw new Error("Could not import the dataset asset.");
        imported.set(id, result.id);
      }
      resolved.push(imported.get(id));
    }
    controller.signal.throwIfAborted();
    return [...new Set(resolved)];
  }

  const error = failure?.scope === scope ? failure.message : "";
  const loading = enabled && projectId && !error &&
    (catalog?.scope !== scope || Boolean(datasetId && !records?.[datasetId]));
  return {
    datasets, datasetId, datasetAssets, allAssets, resolveSelection, readSelection,
    setDatasetId: (id) => setChoice({ scope, id }),
    error, loading, retry: () => setAttempt((value) => value + 1),
    emptyLabel: !projectId ? "Open a workspace to select a dataset" : loading ? "Loading dataset assets…"
      : datasetId ? "No matching assets in this dataset" : "No datasets in this workspace",
  };
}
