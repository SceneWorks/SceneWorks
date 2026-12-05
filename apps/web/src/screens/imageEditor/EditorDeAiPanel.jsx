import React from "react";
import { DE_AI_PRESETS, DE_AI_RANGES } from "./deAiMath.js";
import { IeChevron } from "./metadata.jsx";

const percent = (value) => `${Math.round(value * 100)}%`;
const noise = (value) => `${value.toFixed(2)}%`;

const distortion = (value) => value === 0
  ? "Off"
  : `${percent(Math.abs(value))} ${value > 0 ? "barrel" : "pincushion"}`;

const FINE_TUNE = [
  { key: "radius", label: "High pass radius", format: (value) => `${value.toFixed(2)} px` },
  { key: "shadows", label: "Shadow noise", format: noise },
  { key: "midtones", label: "Midtone noise", format: noise },
  { key: "highlights", label: "Highlight noise", format: noise },
];

// The De-AI tool's panel (SW-7373). Fine-tune shows `deAiResolved`, the radius and noise in
// use on this image, while the sliders move the settings they are scaled from.
export function EditorDeAiPanel({
  working,
  deAiSettings,
  deAiResolved,
  deAiNote,
  deAiIdle,
  deAiReady,
  deAiApplying,
  setDeAiValue,
  resetDeAi,
  applyDeAi,
  actualSize,
}) {
  const slider = (key, label, value) => (
    <label className="ie-field" key={key}>
      <span className="ie-field-top">
        <span className="ie-field-label">{label}</span>
        <span className="ie-field-val">{value}</span>
      </span>
      <input
        className="ie-range"
        disabled={deAiApplying}
        onChange={(event) => setDeAiValue(key, Number(event.target.value))}
        type="range"
        value={deAiSettings[key]}
        {...DE_AI_RANGES[key]}
      />
    </label>
  );

  return (
    <>
      <div className="ie-section">
        {slider("sharpening", "Sharpening", percent(deAiSettings.sharpening))}
        {slider("grain", "Grain", percent(deAiSettings.grain))}
        <label className="ie-field">
          <span className="ie-field-label">Color preset</span>
          <select
            className="ie-select"
            disabled={deAiApplying}
            onChange={(event) => setDeAiValue("preset", event.target.value)}
            value={deAiSettings.preset}
          >
            {DE_AI_PRESETS.map(({ key, label }) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </label>
        {deAiSettings.preset === "none"
          ? null
          : slider("presetStrength", "Preset strength", percent(deAiSettings.presetStrength))}
        <label className="checkline">
          <input
            checked={deAiSettings.camera}
            disabled={deAiApplying}
            onChange={(event) => setDeAiValue("camera", event.target.checked)}
            type="checkbox"
          />
          Camera effects
        </label>
        {deAiSettings.camera ? (
          <>
            {slider("lensDistortion", "Lens distortion", distortion(deAiSettings.lensDistortion))}
            {slider("chromaticAberration", "Chromatic aberration", percent(deAiSettings.chromaticAberration))}
          </>
        ) : null}
        <p className="ie-note">Make this the last step: upscaling or AI edits afterward smear or remove the grain.</p>
      </div>
      <details className="ie-section ie-finetune">
        <summary className="ie-sec-title">
          Fine-tune
          <span className="ie-acc-chev">
            <IeChevron />
          </span>
        </summary>
        <p className="ie-note">
          Values in use at {working.width} × {working.height}. They scale with the image size.
        </p>
        {FINE_TUNE.map(({ key, label, format }) => slider(key, label, format(deAiResolved[key])))}
        <button className="ie-btn block" onClick={actualSize} type="button">
          View at 100%
        </button>
      </details>
      <div className="ie-section">
        {deAiNote ? <p className="ie-note" role="status">{deAiNote}</p> : null}
        <button className="ie-btn block" disabled={deAiApplying} onClick={resetDeAi} type="button">
          Reset
        </button>
        <button className="ie-btn block primary" disabled={!deAiReady || deAiApplying} onClick={applyDeAi} type="button">
          {deAiApplying ? "Applying…" : deAiReady || deAiIdle ? "Apply" : "Updating preview…"}
        </button>
      </div>
    </>
  );
}
