import React from "react";
import { RefModPicker } from "../../components/RefModPicker.jsx";
import { slotLabel } from "../../imageRefModSlots.js";

// Settings tab › RefMods (SW-7367, SW-7368): the saved-RefMod picker for MiniMax-H3-Image, separate
// from the LoRA picker, with the engine's count of the reference slots and tokens the draft takes.
export default function ImageRefModSettings({
  cap,
  catalog,
  composition,
  error,
  onApplyPromptHint,
  presetNotice,
  preview,
  selections,
  setComposition,
  setSelections,
  slots,
}) {
  const { byId, native, refMods, total } = slots;
  const tokens = preview.preview?.totalTokens;
  return (
    <RefModPicker
      cap={cap}
      catalog={catalog}
      composition={composition}
      guideSection="using-refmods-in-image-studio"
      imageReferences={native}
      notice={presetNotice}
      onApplyPromptHint={onApplyPromptHint}
      onChange={setSelections}
      onCompositionChange={setComposition}
      preview={preview}
      selections={selections}
      slotCounts={byId}
    >
      {/* A refused draft packs no slots; the refusal below says what doesn't fit. */}
      {preview.status === "error" ? null : (
        <div className="refmod-totals">
          <p className="refmod-slot-total" role="status">
            <strong>
              {total} of {slots.cap} reference slots used
            </strong>{" "}
            <span className="refmod-meta">
              {`${slotLabel(native)} for reference images, ${slotLabel(refMods)} for RefMods` +
                (tokens === undefined
                  ? ". "
                  : ` — ${tokens.toLocaleString()} reference tokens${
                      preview.preview.nativeConditionTokens === null ? ", reference images not yet counted" : ""
                    }. `) +
                "Each RefMod takes one slot per latent frame."}
            </span>
          </p>
        </div>
      )}
      {preview.status === "unavailable" ? <p className="refmod-note">{preview.error}</p> : null}
      {/* Not a live region: the studio's "Generate errors" list already announces this message. */}
      {error ? <p className="inline-warning">{error}</p> : null}
    </RefModPicker>
  );
}
