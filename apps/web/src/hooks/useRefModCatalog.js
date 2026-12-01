import { useCallback, useEffect, useState } from "react";
import { refModsApi } from "../api/refModsResources.js";
import { isAbortError } from "../api.js";
import { errorMessage } from "../errorMessage.js";

// The saved RefMod catalog (SW-6056, SW-6058), fetched from GET /api/v1/ref-mods: the global library
// plus `projectId`'s (when given). `refreshKey` changes when a RefMod creation or import job
// completes (see `completedRefModJobsKey`), so a newly registered RefMod appears in both studios
// without a manual reload.
export function useRefModCatalog({ token, refreshKey = "", projectId = "" }) {
  const [refMods, setRefMods] = useState([]);
  const [status, setStatus] = useState("loading"); // loading | ready | error
  const [error, setError] = useState("");
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setStatus((current) => (current === "ready" ? current : "loading"));
    refModsApi
      .list(token, { signal: controller.signal }, projectId || undefined)
      .then((items) => {
        setRefMods(Array.isArray(items) ? items : []);
        setError("");
        setStatus("ready");
      })
      .catch((err) => {
        if (isAbortError(err)) return;
        setError(errorMessage(err, "Couldn't load saved RefMods."));
        setStatus("error");
      });
    return () => controller.abort();
  }, [token, refreshKey, reloadTick, projectId]);

  const reload = useCallback(() => setReloadTick((tick) => tick + 1), []);
  return { refMods, status, error, reload };
}
