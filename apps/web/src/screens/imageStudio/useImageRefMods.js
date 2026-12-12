import { useEffect, useMemo, useState } from "react";
import { useRefModCatalog } from "../../hooks/useRefModCatalog.js";
import { useRefModCompositionPreview } from "../../hooks/useRefModCompositionPreview.js";
import { refModPresetDefaults, useRefModPreset } from "../../hooks/useRefModPreset.js";
import { imageRefModError, imageRefModRequest, imageRefModSlots, slotLabel } from "../../imageRefModSlots.js";
import { normalizeRefModComposition, unnamedAxisRefModMessage } from "../../refModComposition.js";
import { completedRefModJobsKey } from "../../refMods.js";
import { DEFAULT_REF_MOD_STRENGTH, maxRefModsForModel, normalizeRefModSelections } from "../../videoModelLimits.js";

const NO_REF_MODS = { outgoing: [], outgoingComposition: null };

const takesRefMods = (model) => maxRefModsForModel(model) > 0;

// Saved RefMods and their composition in Image Studio (SW-7367, SW-7368): the one place their draft
// lives (`selections` / `composition`), the engine's preview of it, and what the next render sends
// (`outgoing` / `outgoingComposition`). Only a model declaring `limits.maxRefMods` (MiniMax-H3-Image)
// shows or sends them; both stay in the draft while another is picked.
//
// `references` are the native references the next render emits (`imageJobReferences`) and
// `nativeCount` how many there are; `scheduler` sets the denoising steps the preview reports.
//
// SW-7369: a replayed recipe replaces both, so an image made without RefMods clears them, and Training
// Studio's "Use in Image Studio" adds its RefMod to the draft and selects a model that takes it.
export function useImageRefMods({
  saved, model, references, nativeCount, scheduler, token, jobs, projectId,
  launch, installedModels, models, modelServesMode, mode, setModel, setMode, setSettingsTab,
  previewEnabled = true,
}) {
  const [selections, setSelections] = useState(() => normalizeRefModSelections(saved.refModIds));
  const [composition, setComposition] = useState(() => normalizeRefModComposition(saved.refModComposition));
  const [dismissedLaunch, setDismissedLaunch] = useState(null);
  const cap = maxRefModsForModel(model);
  const available = cap > 0;
  const catalog = useRefModCatalog({
    token,
    refreshKey: completedRefModJobsKey(jobs),
    projectId,
    enabled: available,
  });
  const { refMods, status } = catalog;

  const launched = launch?.view === "Image" ? launch : null;
  useEffect(() => {
    if (launched?.recipe) {
      const settings = launched.recipe.normalizedSettings ?? {};
      setSelections(normalizeRefModSelections(settings.refModIds));
      setComposition(normalizeRefModComposition(settings.refModComposition));
      return;
    }
    if (!launched?.refModId) return;
    // Always added, even past the cap: `error` then names the RefMod that does not fit and the user
    // chooses what to remove. One already in the draft keeps its settings.
    setSelections((current) =>
      current.some((entry) => entry.id === launched.refModId)
        ? current
        : [...current, { id: launched.refModId, strength: DEFAULT_REF_MOD_STRENGTH }],
    );
    const target = model && takesRefMods(model) ? model : installedModels.find(takesRefMods);
    if (!target) return;
    if (target.id !== model?.id) setModel(target.id);
    if (!modelServesMode(target, mode)) setMode("text_to_image");
    setSettingsTab("refmods");
    // The launch id owns this one-shot; later edits must not replay it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [launched?.id]);
  const notice =
    launched?.refModId && launched.id !== dismissedLaunch && !installedModels.some(takesRefMods) &&
    selections.some((entry) => entry.id === launched.refModId)
      ? `RefMod “${launched.refModName || launched.refModId}” is in this draft, but no installed image model can use it. ` +
        `Download ${models.find((item) => item.type === "image" && takesRefMods(item))?.name ?? "MiniMax-H3-Image"} in Models, then select it here.`
      : null;

  const { outgoing, outgoingComposition } = useMemo(
    () =>
      available
        ? imageRefModRequest({ selections: normalizeRefModSelections(selections), composition, refMods, nativeCount })
        : NO_REF_MODS,
    [available, selections, composition, refMods, nativeCount],
  );
  const changed = outgoing.length > 0 || outgoingComposition !== null;
  const livePreview = useRefModCompositionPreview({
    token,
    enabled: previewEnabled,
    draft: changed
      ? {
          projectId, model: model.id, ...references, advanced: { scheduler },
          refModIds: outgoing, refModComposition: outgoingComposition,
        }
      : null,
    refMods,
  });
  // Dataset sources become Library assets only during submission. Keep catalog/slot checks,
  // but leave asset-backed composition validation to the submitted request's real source.
  const preview = previewEnabled ? livePreview : { status: "idle", preview: null, draft: null, error: "" };
  const slots = imageRefModSlots({ model, selections: outgoing, refMods, nativeCount, resolved: preview });
  const error = changed
    ? imageRefModError({ model, selections: outgoing, refMods, status, maxRefMods: cap }) ||
      unnamedAxisRefModMessage(selections, composition, new Map(refMods.map((refMod) => [refMod.id, refMod.name]))) ||
      (preview.status === "error" ? preview.error : null)
    : null;
  const preset = useRefModPreset({ catalog, setSelections, setComposition });
  return {
    available,
    cap,
    catalog,
    changed,
    composition,
    dismissNotice: () => setDismissedLaunch(launched?.id),
    error,
    notice,
    outgoing,
    outgoingComposition,
    presetDefaults: available ? refModPresetDefaults(selections, composition) : {},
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
