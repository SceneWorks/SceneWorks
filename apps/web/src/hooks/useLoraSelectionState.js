import { useCallback, useEffect, useMemo } from "react";
import { MAX_JOB_LORAS_TOTAL, MAX_USER_JOB_LORAS, loraHasResolvableFamily, loraMatchesModel, loraWeight } from "../presetUtils.js";

export function loraSelectionAtLimit(lora, selectedCount, userCount, reserveBuiltinSlot) {
  return selectedCount >= MAX_JOB_LORAS_TOTAL ||
    (reserveBuiltinSlot && lora.scope !== "builtin" && userCount >= MAX_USER_JOB_LORAS);
}

// The caller owns selection state so a studio can persist/restore its drafts and
// a Character panel can keep its selection local. Both use the same catalog,
// cap, stale selection, and weight rules.
export function useLoraSelectionState({
  loras, model, selectedLoraIds, setSelectedLoraIds, loraWeights, setLoraWeights,
  showIncompatible = false, reserveBuiltinSlot = false, preserveUnresolved = false,
}) {
  const compatibleLoras = useMemo(() => (Array.isArray(loras) ? loras : []).filter((lora) => {
    if (lora.presetManaged || lora.installState === "missing") return false;
    // Unknown families are never runnable, including in show-incompatible mode.
    return showIncompatible ? loraHasResolvableFamily(lora) : loraMatchesModel(lora, model);
  }), [loras, model, showIncompatible]);
  const selectedLoras = useMemo(() => selectedLoraIds.map((id) =>
    compatibleLoras.find((lora) => lora.id === id)).filter(Boolean), [selectedLoraIds, compatibleLoras]);
  const userSelectedLoraCount = selectedLoras.filter((lora) => lora.scope !== "builtin").length;

  useEffect(() => {
    // Studio hydration can restore selections before either catalog is loaded.
    if (preserveUnresolved && (!loras?.length || !model)) return;
    setSelectedLoraIds((ids) => {
      const filtered = ids.filter((id) => compatibleLoras.some((lora) => lora.id === id));
      return filtered.length === ids.length ? ids : filtered;
    });
  }, [compatibleLoras, loras?.length, model, preserveUnresolved, setSelectedLoraIds]);

  const toggleLora = useCallback((lora) => {
    setSelectedLoraIds((ids) => {
      if (ids.includes(lora.id)) return ids.filter((id) => id !== lora.id);
      const selected = ids.map((id) => compatibleLoras.find((item) => item.id === id)).filter(Boolean);
      const userCount = selected.filter((item) => item.scope !== "builtin").length;
      if (loraSelectionAtLimit(lora, ids.length, userCount, reserveBuiltinSlot)) return ids;
      return [...ids, lora.id];
    });
  }, [compatibleLoras, reserveBuiltinSlot, setSelectedLoraIds]);

  const effectiveLoraWeight = useCallback((lora) => {
    const override = loraWeights[lora.id];
    return Number.isFinite(override) ? override : loraWeight(lora);
  }, [loraWeights]);
  const setLoraWeight = useCallback((id, value) => {
    setLoraWeights((current) => ({ ...current, [id]: Number(value) }));
  }, [setLoraWeights]);

  return { compatibleLoras, selectedLoras, userSelectedLoraCount, toggleLora, effectiveLoraWeight, setLoraWeight };
}
