// The reference slots saved RefMods take on MiniMax-H3-Image (SW-7367, SW-7368). The image model packs
// its native reference images first, one slot each, then one slot per RefMod latent frame for each
// copy, within one combined cap.
//
// The engine decides this, through the composition preview (POST /api/v1/video/ref-mods/compose).
// Until the first preview answers, a RefMod is shown at its frames times its copies.

import { maxReferencesForModel } from "./imageReferenceLimits.js";
import { refModAvailability, refModChangedSincePin, refModDisplayName } from "./refMods.js";
import { normalizeRefModOptions, outgoingRefModComposition } from "./refModComposition.js";

// Latent frames of a catalog entry, or null when the entry does not record them.
export function refModFrameCount(refMod) {
  const frames = refMod?.latent?.t ?? refMod?.extraction?.latentShape?.[1];
  return Number.isInteger(frames) && frames > 0 ? frames : null;
}

// One selection's slots before any preview, or null when its frame count isn't known.
function expectedSlots(selection, refMod) {
  if (selection.strength === 0) return 0;
  const frames = refModFrameCount(refMod);
  return frames === null ? null : frames * (selection.options?.copies ?? 1);
}

export const slotLabel = (count) => `${count} slot${count === 1 ? "" : "s"}`;

// Whether an accepted request recorded this selection: a replay or a shared workflow, not a pick or a
// preset (which keeps neither field). The name stays when the user moves to the RefMod's current file.
const fromRequest = (selection) => Boolean(selection.artifactSha256 || selection.name);

// Whether the selection's frame curve is left out: on one latent frame the engine only uses a curve to
// turn the RefMod off, when it is zero everywhere. A replay keeps that; a Video Studio preset's curve,
// which video ignores on one frame, must not turn a still's RefMod off.
export const frameCurveUnsent = (selection, refMod) => refModFrameCount(refMod) === 1 && !fromRequest(selection);

// What an image request sends for the edited `selections` (canonical) and `composition`. A setting
// with nothing to act on is left out, whichever preset or recipe put it there: the frame curve of a
// one-frame RefMod (`frameCurveUnsent`), everything but the step curve without a RefMod, and the step curve too without a
// reference image.
export function imageRefModRequest({ selections, composition, refMods, nativeCount }) {
  const catalog = new Map(refMods.map((refMod) => [refMod.id, refMod]));
  const outgoing = selections.map((selection) => {
    if (!selection.options?.frameCurve || !frameCurveUnsent(selection, catalog.get(selection.id))) return selection;
    const { options: { frameCurve: _unused, ...rest }, ...bare } = selection;
    const options = normalizeRefModOptions(rest);
    return options ? { ...bare, options } : bare;
  });
  return {
    outgoing,
    outgoingComposition: outgoing.length || nativeCount ? outgoingRefModComposition(composition, outgoing.length) : null,
  };
}

// The slots `selections` take beside `nativeCount` reference images: `{ byId, refMods, native, total,
// cap }`. `resolved` is the preview state (`{ preview, draft }`); its counts are the engine's.
export function imageRefModSlots({ model, selections, refMods, nativeCount, resolved }) {
  const catalog = new Map(refMods.map((refMod) => [refMod.id, refMod]));
  const packed = resolved?.preview?.imageSlots;
  const engine = new Map((packed ? resolved.draft.refModIds : []).map(({ id }, at) => [id, packed.perRefMod[at]]));
  const byId = new Map(
    selections.map((selection) => [
      selection.id,
      engine.get(selection.id) ?? expectedSlots(selection, catalog.get(selection.id)),
    ]),
  );
  const taken = [...byId.values()].reduce((sum, slots) => sum + (slots ?? 0), 0);
  return {
    byId,
    refMods: taken,
    native: nativeCount,
    total: nativeCount + taken,
    cap: packed?.cap ?? maxReferencesForModel(model, null) ?? Infinity,
  };
}

// Why the selected RefMods can't render on `model`, from the selection and the catalog, or null. The
// preview reports what only the engine can tell, such as a RefMod that doesn't fit.
export function imageRefModError({ model, selections, refMods, status, maxRefMods }) {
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
  return null;
}
