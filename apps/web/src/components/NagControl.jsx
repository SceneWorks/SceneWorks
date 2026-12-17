import React from "react";
import { NAG_FIELDS } from "../nagControls.js";

// Why the control cannot run NAG here, or null when it can. It is shown beside the toggle so an
// unavailable model or route is explained rather than silently ignored.
function unavailableReason(capability, supported) {
  if (!capability) return "This model does not offer NAG. Turn NAG off to generate.";
  if (!supported) return "NAG is not available in this mode or with pose/control conditioning.";
  return null;
}

// The Normalized Attention Guidance (NAG) control, shared by Image Studio and Video Studio
// (SW-7523). `value` is the studio's NAG draft ({ enabled, negativePrompt, phi, tau, alpha } as
// typed); `capability` is the selected model's declared `NagCapability` (null when it declares
// none) and `supported` whether the current mode/conditioning can run it. The toggle stays usable
// while NAG is on so a restored config can always be turned off. Image Studio loads this lazily, so
// the copy here stays out of its route bundle.
export function NagControl({ label, value: nag, onChange: setNag, capability = null, supported = true }) {
  const note = unavailableReason(capability, supported);
  return (
    <div role="group" aria-label={label} className="studio-settings-group">
      <label className="checkline span-full">
        <input
          type="checkbox"
          checked={nag.enabled}
          disabled={Boolean(note) && !nag.enabled}
          onChange={(event) => setNag((current) => ({ ...current, enabled: event.target.checked }))}
        />
        Normalized Attention Guidance (NAG)
      </label>
      {note ? <p className="studio-note span-full">{note}</p> : null}
      {nag.enabled ? (
        <>
          <label className="prompt-field span-full">
            NAG negative prompt
            <textarea
              value={nag.negativePrompt}
              onChange={(event) => setNag((current) => ({ ...current, negativePrompt: event.target.value }))}
            />
          </label>
          {NAG_FIELDS.map(({ key, label: fieldLabel, min, max }) => (
            <label key={key}>
              {fieldLabel}
              <input
                type="number"
                min={min}
                max={max}
                step="any"
                value={nag[key]}
                onChange={(event) => setNag((current) => ({ ...current, [key]: event.target.value }))}
              />
            </label>
          ))}
        </>
      ) : null}
    </div>
  );
}
