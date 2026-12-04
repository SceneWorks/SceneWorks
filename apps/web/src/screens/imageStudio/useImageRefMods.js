import { useMemo, useState } from "react";
import { useRefModCatalog } from "../../hooks/useRefModCatalog.js";
import { useRefModCompositionPreview } from "../../hooks/useRefModCompositionPreview.js";
import { refModPresetDefaults, useRefModPreset } from "../../hooks/useRefModPreset.js";
import { imageRefModError, imageRefModRequest, imageRefModSlots, slotLabel } from "../../imageRefModSlots.js";
import { normalizeRefModComposition, unnamedAxisRefModMessage } from "../../refModComposition.js";
import { completedRefModJobsKey } from "../../refMods.js";
import { maxRefModsForModel, normalizeRefModSelections } from "../../videoModelLimits.js";

const NO_REF_MODS = { outgoing: [], outgoingComposition: null };

// Saved RefMods and their composition in Image Studio (SW-7367, SW-7368): the one place their draft
// lives (`selections` / `composition`, replaced with `setSelections` / `setComposition`), the engine's
// preview of it, and what the next render sends (`outgoing` / `outgoingComposition`). Only a model declaring
// `limits.maxRefMods` (MiniMax-H3-Image) shows or sends them; the draft stays while another is picked.
//
// `references` are the native references the next render emits (`imageJobReferences`) and
// `nativeCount` how many there are; `scheduler` sets the denoising steps the preview reports.
export function useImageRefMods({ saved, model, references, nativeCount, scheduler, token, jobs, projectId }) {
  const [selections, setSelections] = useState(() => normalizeRefModSelections(saved.refModIds));
  const [composition, setComposition] = useState(() => normalizeRefModComposition(saved.refModComposition));
  const cap = maxRefModsForModel(model);
  const available = cap > 0;
  const catalog = useRefModCatalog({
    token,
    refreshKey: completedRefModJobsKey(jobs),
    projectId,
    enabled: available,
  });
  const { refMods, status } = catalog;
  const { outgoing, outgoingComposition } = useMemo(
    () =>
      available
        ? imageRefModRequest({ selections: normalizeRefModSelections(selections), composition, refMods, nativeCount })
        : NO_REF_MODS,
    [available, selections, composition, refMods, nativeCount],
  );
  const changed = outgoing.length > 0 || outgoingComposition !== null;
  const preview = useRefModCompositionPreview({
    token,
    draft: changed
      ? {
          projectId, model: model.id, ...references, advanced: { scheduler },
          refModIds: outgoing, refModComposition: outgoingComposition,
        }
      : null,
  });
  const slots = imageRefModSlots({ model, selections: outgoing, refMods, nativeCount, resolved: preview });
  const error = changed
    ? imageRefModError({ model, selections: outgoing, refMods, status, maxRefMods: cap }) ||
      unnamedAxisRefModMessage(selections, composition, new Map(refMods.map((refMod) => [refMod.id, refMod.name]))) ||
      (preview.status === "error" ? preview.error : null)
    : null;
  const preset = useRefModPreset({ catalog, cap, setSelections, setComposition });
  return {
    available,
    cap,
    catalog,
    changed,
    composition,
    error,
    outgoing,
    outgoingComposition,
    presetDefaults: refModPresetDefaults(outgoing, outgoingComposition),
    presetFields: preset.fields,
    presetNotice: preset.notice,
    preview,
    selections,
    setComposition,
    setSelections,
    slots,
    summary: outgoing.length
      ? `${outgoing.length} selected · ${slotLabel(slots.refMods)}`
      : outgoingComposition
        ? "Step curve"
        : "None",
  };
}
