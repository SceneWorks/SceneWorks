// The reference slots saved RefMods take on MiniMax-H3-Image (SW-7367). The image model packs its
// native reference images first, one slot each, then one slot per RefMod latent frame for each copy,
// within one combined cap (`limits.maxReferenceAssets`). A RefMod at strength 0 takes none.
//
// The API decides this from the files it validated (crates/sceneworks-core/src/refmod/image_slots.rs);
// this mirrors the rule so Image Studio can show the count and explain a selection that won't fit.

import { maxReferencesForModel } from "./imageReferenceLimits.js";
import { refModAvailability, refModChangedSincePin, refModDisplayName } from "./refMods.js";

// Latent frames of a catalog entry, or null when the entry does not record them.
export function refModFrameCount(refMod) {
  const frames = refMod?.latent?.t ?? refMod?.extraction?.latentShape?.[1];
  return Number.isInteger(frames) && frames > 0 ? frames : null;
}

// The slots one selection takes, or null when its frame count isn't known (no longer catalogued).
export function refModSlotCount(selection, refMod) {
  if (selection.strength === 0) return 0;
  const frames = refModFrameCount(refMod);
  return frames === null ? null : frames * (selection.options?.copies ?? 1);
}

export const slotLabel = (count) => `${count} slot${count === 1 ? "" : "s"}`;

// What the selection takes beside `nativeCount` reference images: `{ byId, refMods, native, total,
// cap, error }`. `error` names the first RefMod that goes over the cap, as the API's refusal does.
export function imageRefModSlots({ model, selections, refMods, nativeCount }) {
  const catalog = new Map(refMods.map((refMod) => [refMod.id, refMod]));
  const cap = maxReferencesForModel(model, null) ?? Infinity;
  const byId = new Map();
  let total = nativeCount;
  let error = null;
  for (const selection of selections) {
    const refMod = catalog.get(selection.id);
    const slots = refModSlotCount(selection, refMod);
    byId.set(selection.id, slots);
    if (!slots) continue;
    if (!error && total + slots > cap) {
      error =
        `${refModDisplayName(refMod, selection)} needs ${slotLabel(slots)}, but ${total} of ${cap} are already taken. ` +
        "Remove reference images or RefMods, or use a RefMod with fewer frames.";
    }
    total += slots;
  }
  return { byId, refMods: total - nativeCount, native: nativeCount, total, cap, error };
}

// Why the selected RefMods can't render on `model` as they are, or null.
export function imageRefModError({ model, selections, refMods, status, maxRefMods, slots }) {
  if (selections.length > maxRefMods) {
    return `${model?.name ?? "This model"} takes up to ${maxRefMods} RefMods — remove ${selections.length - maxRefMods}.`;
  }
  if (status === "ready") {
    const catalog = new Map(refMods.map((refMod) => [refMod.id, refMod]));
    for (const selection of selections) {
      const refMod = catalog.get(selection.id);
      const name = refModDisplayName(refMod, selection);
      if (!refMod) return `RefMod ${name} is no longer saved. Remove it to generate.`;
      const availability = refModAvailability(refMod);
      if (!availability.usable) return `RefMod ${name}: ${availability.message}`;
      if (refModChangedSincePin(refMod, selection)) {
        return `RefMod ${name} has changed since this image was made. Use its current file or remove it to generate.`;
      }
    }
  }
  return slots.error ? `RefMod ${slots.error}` : null;
}
