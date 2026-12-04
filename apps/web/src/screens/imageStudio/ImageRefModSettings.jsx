import React from "react";
import { RefModPicker } from "../../components/RefModPicker.jsx";
import { slotLabel } from "../../imageRefModSlots.js";

// Settings tab › RefMods (SW-7367): the saved-RefMod picker for MiniMax-H3-Image, separate from the
// LoRA picker, with the reference slots each RefMod takes and how many are left.
export default function ImageRefModSettings({ cap, catalog, error, selections, setSelections, slots }) {
  const { byId, native, refMods, total } = slots;
  return (
    <RefModPicker
      cap={cap}
      catalog={catalog}
      guideSection="using-refmods-in-image-studio"
      onChange={setSelections}
      selections={selections}
      slotCounts={byId}
    >
      <p className="refmod-slot-total" data-over={total > slots.cap || undefined}>
        <strong>
          {total} of {slots.cap} reference slots used
        </strong>{" "}
        <span className="muted">
          {`${slotLabel(native)} for reference images, ${slotLabel(refMods)} for RefMods. ` +
            "Each RefMod takes one slot per latent frame."}
        </span>
      </p>
      {error ? <p className="inline-warning">{error}</p> : null}
    </RefModPicker>
  );
}
