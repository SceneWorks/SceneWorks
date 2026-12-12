import React from "react";

export function Ideogram46Controls({ options, onChange, edit, tiers = [] }) {
  const update = (key, value) => onChange({ ...options, [key]: value });
  return <fieldset><legend>Ideogram 4.6 Dev</legend>
    {tiers.length > 0 && <label>Precision<select value={options.tier ?? ""} onChange={(event) => update("tier", event.target.value)}>
      {!options.tier && <option value="">Select an installed package</option>}
      {tiers.map((row) => <option key={row.tier} value={row.tier} disabled={row.disabled}>{row.label}</option>)}
    </select></label>}
    <label>Prompt mode
      <select value={options.promptMode} onChange={(event) => update("promptMode", event.target.value)}>
        <option value="magic">Plain text with local Magic Prompt</option>
        <option value="raw">Raw plain text</option>
        <option value="structured">Structured JSON caption</option>
      </select>
    </label>
    {options.promptMode === "magic" && <details><summary>Magic Prompt settings</summary>
      <label>Maximum new tokens<input type="number" min="1" max="4096" step="1" placeholder="4096" value={options.enhanceMaxTokens ?? ""} onChange={(event) => update("enhanceMaxTokens", event.target.value)} /></label>
      <label>Temperature<input type="number" min="0" max="2" step="any" placeholder="0.7" value={options.enhanceTemperature ?? ""} onChange={(event) => update("enhanceTemperature", event.target.value)} /></label>
    </details>}
    <details><summary>Logit-normal sampler</summary>
      {Object.entries({ mu: ["Mean (μ)", 1.25], std: ["Standard deviation", 2.25], alpha: ["Resolution shift (α)", 0.25] }).map(([key, [label, fallback]]) =>
        <label key={key}>{label}<input type="number" step="any" placeholder={String(fallback)} value={options[key] ?? ""} onChange={(event) => update(key, event.target.value)} /></label>
      )}
    </details>
    {edit && <>
      <label><input type="checkbox" checked={options.matchFirst} onChange={(event) => update("matchFirst", event.target.checked)} />Use the first reference’s original dimensions</label>
      <label><input type="checkbox" checked={options.snapback} onChange={(event) => update("snapback", event.target.checked)} />Snapback · restore unchanged pixels when output and first reference sizes match</label>
    </>}
  </fieldset>;
}
