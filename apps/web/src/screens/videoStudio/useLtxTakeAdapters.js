import { useEffect, useState } from "react";
import { assetsApi } from "../../api/assetsResources.js";
import { ensureFullAsset, isSummaryAsset } from "../../assetCatalog.js";
import { LTX23_CONTINUITY_MODEL, ltxSavedContinuity } from "../../ltxContinuity.js";
import { recipeLoraId } from "../../recipeFields.js";

export function ltxTakeAdapterStack(asset) {
  const recipe = asset?.recipe;
  if (recipe?.model !== LTX23_CONTINUITY_MODEL || !Array.isArray(recipe.loras)) return null;
  const stack = recipe.loras.map((lora) => ({
    id: recipeLoraId(lora),
    name: lora?.name,
    // This is the native default for older weightless recipe entries, not today's catalog default.
    weight: lora?.weight == null || lora.weight === "" ? 1 : Number(lora.weight),
  }));
  return stack.every(({ id, weight }) => typeof id === "string" && id.trim() && Number.isFinite(weight))
    ? stack : null;
}

export function sameLtxAdapterStack(required, selected) {
  return required.length === selected.length && required.every(
    ({ id, weight }, index) => selected[index].id === id && Math.fround(selected[index].weight) === Math.fround(weight),
  );
}

export function useLtxTakeAdapters(asset, token) {
  const [request, setRequest] = useState(null);
  const [attempt, setAttempt] = useState(0);
  const summary = isSummaryAsset(asset) ? asset : null;
  useEffect(() => {
    if (!summary) return;
    const controller = new AbortController();
    ensureFullAsset(summary, (projectId, id) => assetsApi.item(projectId, id, token, { signal: controller.signal }))
      .then((full) => {
        const stack = full.id === summary.id && full.projectId === summary.projectId &&
          ltxSavedContinuity(full)?.digest === ltxSavedContinuity(summary)?.digest
          ? ltxTakeAdapterStack(full) : null;
        if (!controller.signal.aborted) setRequest({ summary, attempt, stack });
      })
      .catch(() => {
        if (!controller.signal.aborted) setRequest({ summary, attempt, stack: null });
      });
    return () => controller.abort();
  }, [summary, token, attempt]);

  const current = summary && request?.summary === summary && request.attempt === attempt ? request : null;
  return {
    stack: summary ? current?.stack ?? null : ltxTakeAdapterStack(asset),
    loading: Boolean(summary && !current),
    retry: summary && current && !current.stack ? () => setAttempt((value) => value + 1) : null,
  };
}
