import { useEffect, useMemo, useState } from "react";
import { useRefModCatalog } from "../../hooks/useRefModCatalog.js";
import { imageRefModError, imageRefModSlots, slotLabel } from "../../imageRefModSlots.js";
import { normalizeRefModComposition, outgoingRefModComposition } from "../../refModComposition.js";
import { completedRefModJobsKey } from "../../refMods.js";
import { DEFAULT_REF_MOD_STRENGTH, maxRefModsForModel, normalizeRefModSelections } from "../../videoModelLimits.js";

const takesRefMods = (model) => maxRefModsForModel(model) > 0;

// Saved RefMods in Image Studio (SW-7367): the draft's selection and composition, the slots they take
// beside the reference images, and what the next render sends. Only a model declaring
// `limits.maxRefMods` (MiniMax-H3-Image) shows or sends them; both stay in the draft while another is
// picked.
//
// SW-7369: a replayed recipe replaces both, so an image made without RefMods clears them, and Training
// Studio's "Use in Image Studio" adds its RefMod to the draft and selects a model that takes it.
export function useImageRefMods({
  saved, model, nativeCount, token, jobs, projectId,
  launch, installedModels, models, modelServesMode, mode, setModel, setMode, setSettingsTab,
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

  const outgoing = useMemo(() => (available ? normalizeRefModSelections(selections) : []), [available, selections]);
  const outgoingComposition = available ? outgoingRefModComposition(composition, outgoing.length) : null;
  const slots = useMemo(
    () => imageRefModSlots({ model, selections: outgoing, refMods, nativeCount }),
    [model, outgoing, refMods, nativeCount],
  );
  const error = outgoing.length
    ? imageRefModError({ model, selections: outgoing, refMods, status, maxRefMods: cap, slots })
    : null;
  const summary = outgoing.length ? `${outgoing.length} selected · ${slotLabel(slots.refMods)}` : "None";
  return {
    available, cap, catalog, composition, error, outgoing, outgoingComposition, selections, setComposition,
    setSelections, slots, summary, notice, dismissNotice: () => setDismissedLaunch(launched?.id),
  };
}
