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
  }, [scope, source]);

  const available = Boolean(scope && source);
  const start = useCallback(async () => {
    if (!available || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    const identity = { scope, source, sourceName: name };
    setRun({ ...identity, status: "running" });
    try {
      const result = await runImageAiAnalysis({ projectId: scope, assetId: id, datasetPath, file, signal, token });
      if (!signal.aborted) setRun({ ...identity, status: "completed", result });
    } catch (error) {
      if (!signal.aborted) setRun({ ...identity, status: "failed", error });
    } finally {
      if (request.current === controller) request.current = null;
    }
  }, [available, datasetPath, file, id, name, scope, source, token]);

  return {
    available,
    start,
    dialog: available && run?.scope === scope && run.source === source
      ? { run, token, onClose: close, onRetry: start }
      : null,
  };
}
