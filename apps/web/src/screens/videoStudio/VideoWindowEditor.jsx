import React from "react";
import { editVideoWindow, formatVideoWindowDuration, videoWindowAt } from "../../videoWindows.js";

export function VideoWindowEditor({ settings, onChange, count, windowIndex, onSelectWindow, plan, disabled = false }) {
  const current = settings.windows?.find(({ window }) => window === windowIndex);
  const range = plan ? videoWindowAt(plan, windowIndex) : null;
  const edit = (value) => onChange(editVideoWindow(settings, windowIndex, value));
  return (
    <fieldset className="video-window-editor" disabled={disabled}>
      <legend>Window direction</legend>
      <label className="studio-field">
        Window number
        <input type="number" min={1} max={count} step={1} value={windowIndex + 1}
          onChange={(event) => {
            const index = Number(event.target.value) - 1;
            if (Number.isInteger(index) && index >= 0 && index < count) onSelectWindow(index);
          }} />
      </label>
      {range ? <p className="field-hint">
        Starts at {formatVideoWindowDuration(range.start, plan.fps)}. Contributes frames {range.outputStart + 1}–{range.outputEnd}.
      </p> : null}
      <label className="studio-field">
        Window prompt
        <textarea rows={2} value={current?.prompt ?? ""} placeholder="Use the global prompt"
          onChange={(event) => edit({ prompt: event.target.value })} />
      </label>
      <label className="studio-field">
        Window seed
        <input inputMode="numeric" maxLength={20} value={current?.seed ?? ""} placeholder="Derive from the master seed"
          onChange={(event) => edit({ seed: event.target.value })} />
      </label>
      {current ? <button type="button" className="secondary-action" onClick={() => edit({ prompt: "", seed: "" })}>Clear window override</button> : null}
      <p className="field-hint">{(settings.windows?.length ?? 0).toLocaleString()} window overrides saved in this draft.</p>
      {(settings.windows ?? []).filter(({ window }) => window >= count).map(({ window }) => (
        <button type="button" className="secondary-action" key={window}
          onClick={() => onChange(editVideoWindow(settings, window, { prompt: "", seed: "" }))}>
          Remove unavailable window {window + 1} override
        </button>
      ))}
    </fieldset>
  );
}
