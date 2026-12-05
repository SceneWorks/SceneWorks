import React from "react";

import { hasReadyWorker } from "../../appHelpers.js";
import { useAppContext } from "../../context/AppContext.js";
import { DLSS5_MIN_SIDE, DLSS5_STYLES } from "../../imageJobs.js";

const AMOUNTS = [
  { key: "strength", label: "Strength", note: "How much of the change to keep. Above 100% exaggerates it." },
  { key: "structure", label: "Structure", note: "Fine shape and texture detail." },
  { key: "tone", label: "Tone", note: "Local light and contrast." },
];

// The DLSS 5 tool (SW-F396): runs the host's own video2dlssnr over everything visible and adds the
// result as a new layer, so it can be blended, hidden or undone.
export function EditorDlss5Panel({ working, settings, onChange, onRun, busy }) {
  const { visibleWorkers = [], requestedGpu = "auto" } = useAppContext();
  const ready = hasReadyWorker(visibleWorkers, "image_dlss5");
  const readyHere =
    requestedGpu === "auto" ||
    hasReadyWorker(visibleWorkers.filter((worker) => worker.gpuId === requestedGpu), "image_dlss5");

  let blocked = null;
  if (!ready) {
    blocked =
      "DLSS 5 is not set up. In the SceneWorks desktop app for Windows, open Settings > Device and choose your " +
      "video2dlssnr folder. It needs an RTX 50-series card.";
  } else if (!readyHere) {
    blocked = `GPU ${requestedGpu} can't run DLSS 5. Choose another GPU or Auto.`;
  } else if (working && Math.min(working.width, working.height) < DLSS5_MIN_SIDE) {
    blocked = `DLSS 5 needs an image at least ${DLSS5_MIN_SIDE} pixels on each side.`;
  }

  const set = (key, value) => onChange({ ...settings, [key]: value });
  const amount = (key, label, note) => (
    <label className="ie-field" key={key}>
      <span className="ie-field-top">
        <span className="ie-field-label">{label}</span>
        <span className="ie-field-val">{Math.round(settings[key] * 100)}%</span>
      </span>
      <input
        className="ie-range"
        disabled={busy}
        max={2}
        min={0}
        onChange={(event) => set(key, Number(event.target.value))}
        step={0.05}
        type="range"
        value={settings[key]}
      />
      {note ? <span className="ie-note">{note}</span> : null}
    </label>
  );

  return (
    <>
      <div className="ie-section">
        <div className="ie-sec-title">Style</div>
        <div className="ie-seg wrap" role="group" aria-label="Style">
          {DLSS5_STYLES.map(({ key, label }) => (
            <button
              aria-pressed={settings.style === key}
              className="ie-seg-btn"
              data-active={settings.style === key}
              disabled={busy}
              key={key}
              onClick={() => set("style", key)}
              type="button"
            >
              {label}
            </button>
          ))}
        </div>
        {AMOUNTS.map(({ key, label, note }) => amount(key, label, note))}
        <label className="checkline">
          <input
            checked={settings.skin !== null}
            disabled={busy}
            onChange={(event) => set("skin", event.target.checked ? 1 : null)}
            type="checkbox"
          />
          Adjust skin separately
        </label>
        {settings.skin === null ? null : amount("skin", "Skin detail")}
      </div>
      <div className="ie-section">
        <p className="ie-note">
          Experimental. Works on everything visible and adds the result as a new layer. To try other settings from the
          same picture, hide or undo the last result first.
        </p>
        {blocked ? <p className="ie-note" role="status">{blocked}</p> : null}
        <button className="ie-btn block primary" disabled={Boolean(blocked) || busy || !working} onClick={onRun} type="button">
          Apply DLSS 5
        </button>
      </div>
    </>
  );
}
