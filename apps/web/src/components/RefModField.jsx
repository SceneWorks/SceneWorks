import React from "react";
import { InfoTip } from "./InfoTip.jsx";
import "./RefMods.css";

// A RefMod form field: the label and its (i) on one line, the control under them. The RefMod screens
// share RefMods.css, which this module loads for them. `helpTarget` ("<topic>#<anchor>") adds the
// (i)'s "Learn more" link to that help section.
export function RefModField({ label, help, helpTarget, className, children }) {
  return (
    <label className={className ? `refmod-field ${className}` : "refmod-field"}>
      <span className="field-label">
        {label}
        {help ? <InfoTip help={helpTarget} label={`About ${label}`}>{help}</InfoTip> : null}
      </span>
      {children}
    </label>
  );
}

// A 0–1 (or −1–1) slider with its value beside it. `ends` names its two ends.
export function RefModSlider({ label, value, onChange, min = "0", max = "1", ends }) {
  return (
    <span className="refmod-slider">
      {ends ? <span aria-hidden="true">{ends[0]}</span> : null}
      <input
        aria-label={label}
        max={max}
        min={min}
        onChange={(event) => onChange(Number(event.target.value))}
        step="0.05"
        type="range"
        value={value}
      />
      {ends ? <span aria-hidden="true">{ends[1]}</span> : null}
      <output>{Number(value).toFixed(2)}</output>
    </span>
  );
}
