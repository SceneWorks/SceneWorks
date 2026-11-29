import { useCallback, useEffect, useRef, useState } from "react";
import { useAppStaticOptional } from "../context/AppContext.js";

export function useImageAiAnalysis({ assetId, projectId, file, sourceName, enabled = true }) {
  const { activeProject, token } = useAppStaticOptional() ?? {};
  const scope = enabled ? (projectId ?? activeProject?.id) : null;
  const source = assetId || file;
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
    const identity = { scope, source, sourceName };
    setRun({ ...identity, status: "running" });
    try {
      const { runImageAiAnalysis } = await import("../imageAiAnalysis.js");
      if (signal.aborted) return;
      const result = await runImageAiAnalysis({ projectId: scope, assetId, file, signal, token });
      if (!signal.aborted) setRun({ ...identity, status: "completed", result });
    } catch (error) {
      if (!signal.aborted) setRun({ ...identity, status: "failed", error });
    } finally {
      if (request.current === controller) request.current = null;
    }
  }, [assetId, available, file, scope, source, sourceName, token]);

  return {
    available,
    start,
    dialog: available && run?.scope === scope && run.source === source
      ? { run, token, onClose: close, onRetry: start }
      : null,
  };
}
