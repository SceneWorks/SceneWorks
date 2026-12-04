import { useMemo, useState } from "react";
import { useRefModCatalog } from "../../hooks/useRefModCatalog.js";
import { imageRefModError, imageRefModSlots, slotLabel } from "../../imageRefModSlots.js";
import { completedRefModJobsKey } from "../../refMods.js";
import { maxRefModsForModel, normalizeRefModSelections } from "../../videoModelLimits.js";

// Saved RefMods in Image Studio (SW-7367): the draft's selection, the slots it takes beside the
// reference images, and what the next render sends. Only a model declaring `limits.maxRefMods`
// (MiniMax-H3-Image) shows or sends them; the selection stays in the draft while another is picked.
export function useImageRefMods({ saved, model, nativeCount, token, jobs, projectId }) {
  const [selections, setSelections] = useState(() => normalizeRefModSelections(saved));
  const cap = maxRefModsForModel(model);
  const available = cap > 0;
  const catalog = useRefModCatalog({
    token,
    refreshKey: completedRefModJobsKey(jobs),
    projectId,
    enabled: available,
  });
  const { refMods, status } = catalog;
  const outgoing = useMemo(() => (available ? normalizeRefModSelections(selections) : []), [available, selections]);
  const slots = useMemo(
    () => imageRefModSlots({ model, selections: outgoing, refMods, nativeCount }),
    [model, outgoing, refMods, nativeCount],
  );
  const error = outgoing.length
    ? imageRefModError({ model, selections: outgoing, refMods, status, maxRefMods: cap, slots })
    : null;
  const summary = outgoing.length ? `${outgoing.length} selected · ${slotLabel(slots.refMods)}` : "None";
  return { available, cap, catalog, error, outgoing, selections, setSelections, slots, summary };
}
