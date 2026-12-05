import { useCallback, useEffect, useRef, useState } from "react";
import { useAppStaticOptional } from "../context/AppContext.js";
import { runImageAiAnalysis } from "../imageAiAnalysis.js";

export function useImageAiAnalysis({ asset, assetId, projectId, file, sourceName, enabled = true }) {
  const { activeProject, token } = useAppStaticOptional() ?? {};
  const scope = enabled ? (projectId ?? asset?.projectId ?? activeProject?.id) : null;
  const datasetAsset = asset?.datasetOwned || asset?.datasetOnly;
  const datasetPath = datasetAsset ? asset.file?.path : null;
  const id = datasetAsset ? null : (asset?.id ?? assetId);
  const source = id || datasetPath || file;
  const linkedId = asset?.extra?.editor === "image_editor" ? asset.lineage?.sourceAssetId : null;
  const originalId = id && linkedId && linkedId !== id ? linkedId : null;
  const name = sourceName ?? asset?.displayName;
  const request = useRef(null);
  const [run, setRun] = useState(null);
  const close = useCallback(() => {
    request.current?.abort();
    request.current = null;
    setRun(null);
  }, []);

  useEffect(() => {
    setRun(null);
    return () => {
      request.current?.abort();
      request.current = null;
    };
  }, [scope, source, originalId]);

  const available = Boolean(scope && source);
  const submit = useCallback(async (retryIndex) => {
    if (!available || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    const inputs = [{ assetId: id, datasetPath, file }];
    if (originalId) inputs.push({ assetId: originalId });
    const shouldSubmit = (index) => retryIndex === undefined || retryIndex === index;
    setRun((previous) => ({
      scope,
      source,
      originalId,
      sourceName: name,
      analyses: inputs.map((_, index) =>
        shouldSubmit(index) ? { status: "running" } : previous.analyses[index],
      ),
    }));
    await Promise.all(inputs.map(async (input, index) => {
      if (!shouldSubmit(index)) return;
      let outcome;
      try {
        const result = await runImageAiAnalysis({ projectId: scope, ...input, signal, token });
        outcome = { status: "completed", result };
      } catch (error) {
        outcome = { status: "failed", error };
      }
      if (!signal.aborted) {
        setRun((current) => ({
          ...current,
          analyses: current.analyses.map((entry, position) => position === index ? outcome : entry),
        }));
      }
    }));
    if (request.current === controller) request.current = null;
  }, [available, datasetPath, file, id, name, originalId, scope, source, token]);
  const start = useCallback(() => submit(), [submit]);

  return {
    available,
    start,
    dialog: available && run?.scope === scope && run.source === source && run.originalId === originalId
      ? { run, token, onClose: close, onRetry: submit }
      : null,
  };
}
