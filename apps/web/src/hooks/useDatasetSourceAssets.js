import { useEffect, useMemo, useState } from "react";
import { assetsApi } from "../api/assetsResources.js";

// Dataset sources are read-only asset views, resolved on demand rather than copied
// into the catalog. Saved studio selections and recipes can reopen the same IDs.
export function useDatasetSourceAssets({ assets, assetIds, projectId, token }) {
  const missing = JSON.stringify([...new Set(assetIds.filter((id) =>
    typeof id === "string" && id.startsWith("dataset-item:") && !assets.some((asset) => asset.id === id),
  ))]);
  const scope = JSON.stringify([projectId, token]);
  const [resolved, setResolved] = useState(null);
  useEffect(() => {
    const ids = JSON.parse(missing);
    if (!projectId || !ids.length) return;
    const controller = new AbortController();
    Promise.allSettled(ids.map((id) => assetsApi.item(projectId, id, token, { signal: controller.signal })))
      .then((results) => {
        if (!controller.signal.aborted) setResolved({ scope, assets: results.flatMap((result, index) =>
          result.status === "fulfilled" && result.value?.id === ids[index] ? [result.value] : [],
        ) });
      });
    return () => controller.abort();
  }, [missing, projectId, scope, token]);
  return useMemo(() => {
    if (resolved?.scope !== scope) return assets;
    const ids = new Set(JSON.parse(missing));
    return [...assets, ...resolved.assets.filter((asset) => ids.has(asset.id))];
  }, [assets, missing, resolved, scope]);
}
