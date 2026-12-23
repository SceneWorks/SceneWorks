import React, { useState } from "react";

export function MossOrdinaryControls({ options, disabled, onChange, uncondPlaceholder = "[22] (author default); [] disables", showTrainingShift = true }) {
  return <>
    {showTrainingShift ? <label>Training shift<MossNumberInput disabled={disabled} value={options.training_shift ?? 1} onChange={(value) => onChange("training_shift", value)} /></label> : null}
    <label>Unconditional skip layers<MossLayerInput disabled={disabled} value={options.uncond_skip_layers} placeholder={uncondPlaceholder} onChange={(value) => onChange("uncond_skip_layers", value)} /></label>
    {/* The part of the schedule in which those layers leave the unconditional (negative) pass. A
        restored setting without one follows the SLG window, else the whole run: its placeholder shows
        which, so the box never claims a window the request will not send. */}
    {["start", "stop"].map((edge) => {
      const key = `uncond_skip_${edge}`;
      const implicit = options.slg ? options.slg[edge] : edge === "start" ? 0 : 1;
      return <label key={key}>Unconditional skip {edge}<MossNumberInput disabled={disabled} max={1} value={options[key] ?? ""} placeholder={String(implicit)} onChange={(value) => onChange(key, value)} /></label>;
    })}
    <label className="checkline"><input disabled={disabled} type="checkbox" checked={Boolean(options.slg)} onChange={(event) => onChange("slg", event.target.checked ? { layers: [22], scale: 1, start: 0, stop: 1 } : null)} />Skip-layer guidance</label>
    {options.slg ? <>
      <label>SLG layers<MossLayerInput disabled={disabled} value={options.slg.layers} emptyValue={[]} onChange={(value) => onChange("slg", { ...options.slg, layers: value })} /></label>
      {["scale", "start", "stop"].map((key) => <label key={key}>SLG {key}<MossNumberInput disabled={disabled} max={key === "scale" ? undefined : 1} value={options.slg[key]} onChange={(value) => onChange("slg", { ...options.slg, [key]: value })} /></label>)}
    </> : null}
  </>;
}

// The browser reports "" for a number in progress, such as ".". Reading that as 0 rewrote the box, so
// ".5" became 5. Keep what is typed and send only finished numbers; leaving the box shows the value in use.
function MossNumberInput({ value, onChange, ...props }) {
  const [draft, setDraft] = useState(null);
  return <input {...props} type="number" min="0" step="any" value={draft ?? value} onBlur={() => setDraft(null)} onChange={(event) => {
    const text = event.target.value;
    setDraft(text);
    if (text !== "" && Number.isFinite(Number(text))) onChange(Number(text));
  }} />;
}

const mossLayerText = (value) => value == null ? "" : typeof value === "string" ? value : JSON.stringify(value);

function MossLayerInput({ value, onChange, emptyValue = null, ...props }) {
  return <input {...props} value={mossLayerText(value)} onChange={(event) => {
    const text = event.target.value;
    let next = text;
    try { next = text.trim() === "" ? emptyValue : JSON.parse(text) ?? emptyValue; }
    catch { /* Keep incomplete JSON editable until it becomes a valid layer list. */ }
    onChange(next);
  }} />;
}
