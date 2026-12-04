import React from "react";
import { RefModCompositionPanel } from "../../components/RefModCompositionPanel.jsx";
import { RefModPicker } from "../../components/RefModPicker.jsx";
import { slotLabel } from "../../imageRefModSlots.js";

// Settings tab › RefMods (SW-7367, SW-7368): the saved-RefMod picker for MiniMax-H3-Image, separate
// from the LoRA picker, the engine's count of the reference slots and tokens the draft takes, and the
// composition controls Video Studio has, closed until they are wanted.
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
      guideSection="using-refmods-in-image-studio"
      onChange={setSelections}
      selections={selections}
      slotCounts={byId}
    >
      {presetNotice ? <p className="inline-warning refmod-preset-notice">{presetNotice}</p> : null}
      {/* A refused draft packs no slots; the refusal below says what doesn't fit. */}
      {preview.status === "error" ? null : (
        <p className="field-hint refmod-slot-total" role="status">
          <strong>
            {total} of {slots.cap} reference slots used
          </strong>{" "}
          {`${slotLabel(native)} for reference images, ${slotLabel(refMods)} for RefMods` +
            (tokens === undefined
              ? ". "
              : ` — ${tokens.toLocaleString()} reference tokens${
                  preview.preview.nativeConditionTokens === null ? ", reference images not yet counted" : ""
                }. `) +
            "Each RefMod takes one slot per latent frame."}
        </p>
      )}
      {preview.status === "unavailable" ? <p className="muted">{preview.error}</p> : null}
      {/* Not a live region: the studio's "Generate errors" list already announces this message. */}
      {error ? <p className="inline-warning">{error}</p> : null}
      {selections.length || native || composition ? (
        <details className="refmod-composition-disclosure">
          <summary>
            Composition
            <span className="muted">
              {composition || selections.some(({ options }) => options) ? "Customized" : "Default"}
            </span>
          </summary>
          <RefModCompositionPanel
            catalog={catalog}
            composition={composition}
            imageReferences={native}
            onApplyPromptHint={onApplyPromptHint}
            onCompositionChange={setComposition}
            onSelectionsChange={setSelections}
            preview={preview}
            selections={selections}
          />
        </details>
      ) : null}
    </RefModPicker>
  );
}
