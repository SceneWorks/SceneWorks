import React from "react";
import { tierLabel } from "../../quantTier.js";
import {
  MINIMAX_H3_DEFAULT_OVERLAP,
  MINIMAX_H3_FPS,
  minimaxH3CarryLengths,
  minimaxH3ContinuitySummary,
  minimaxH3InitialLinkedSettings,
  minimaxH3SavedContinuity,
} from "../../minimaxH3Composition.js";

export function h3FrameDuration(frames) {
  return `${frames} ${frames === 1 ? "frame" : "frames"} (${(frames / MINIMAX_H3_FPS).toFixed(2)} s)`;
}

function FrameOptions({ values, format = h3FrameDuration }) {
  return values.map((frames) => <option key={frames} value={frames}>{format(frames)}</option>);
}

export function H3ContinuityControls({ kind, settings, setSettings, frames, source, sceneOrigin, linkedTier, ready, onStartNewScene }) {
  const linked = kind === "linked";
  const saved = minimaxH3SavedContinuity(source);
  const hasAudio = saved?.hasAudio === true;
  const summary = settings ? minimaxH3ContinuitySummary(settings, frames) : null;
  const captureLengths = minimaxH3CarryLengths(frames);
  const autoCaptureTail = minimaxH3ContinuitySummary({}, frames).captureTail;
  const overlapLengths = minimaxH3CarryLengths(frames, saved?.tailFrames);
  const overlap = summary?.overlap ?? MINIMAX_H3_DEFAULT_OVERLAP;
  const redrawLengths = overlapLengths.includes(overlap)
    ? Array.from({ length: Math.ceil(overlap / 17) }, (_, index) => index * 17)
    : [0];
  const setNumber = (key, value) => setSettings({ ...settings, [key]: value === "" ? undefined : Number(value) });
  const sceneName = saved?.sceneOriginAssetId === source?.id
    ? "Source clip"
    : sceneOrigin?.displayName ?? sceneOrigin?.name ?? "Original scene saved with this take";
  return (
    <div className="studio-field span-2 video-checkline-field">
      <label className="checkline">
        <input
          checked={Boolean(settings)}
          disabled={linked && !hasAudio && !settings}
          onChange={(event) => setSettings(event.target.checked
            ? linked ? minimaxH3InitialLinkedSettings(saved) : {}
            : null)}
          type="checkbox"
        />
        {linked ? "Use linked continuation" : "Save continuity for linked clips"}
      </label>
      {linked && !saved && !settings && source ? (
        <p className="field-hint">This clip has no saved continuity. Use ordinary Extend or render a clip with continuity enabled.</p>
      ) : null}
      {linked && saved && !hasAudio && !settings ? (
        <p className="field-hint">This clip has no saved native audio. Use ordinary Extend.</p>
      ) : null}
      {linked && settings && saved ? (
        <>
          <p className="field-hint">
            Source take: {source.displayName ?? source.name ?? "Selected clip"} · Scene origin: {sceneName}
            {linkedTier ? ` · Model tier: ${tierLabel(linkedTier)}` : ""}
          </p>
          <label>
            Motion overlap
            <select
              value={overlapLengths.includes(overlap) ? overlap : ""}
              onChange={(event) => setNumber("overlapFrames", event.target.value)}
            >
              {!overlapLengths.includes(overlap) ? <option value="" disabled>{overlap} frames (unavailable)</option> : null}
              <FrameOptions values={overlapLengths} />
            </select>
          </label>
          <label>
            Regenerate overlap
            <select
              value={redrawLengths.includes(summary.regenerate) ? summary.regenerate : ""}
              onChange={(event) => setNumber("regenerateFrames", event.target.value)}
            >
              {!redrawLengths.includes(summary.regenerate) ? <option value="" disabled>{summary.regenerate} frames (unavailable)</option> : null}
              <FrameOptions values={redrawLengths} format={(value) => value === 0 ? "None" : h3FrameDuration(value)} />
            </select>
          </label>
          {hasAudio || summary.audioHold > 0 ? (
            <label>
              Audio hold (frames)
              <input
                min={0}
                max={overlap}
                placeholder={`Auto (${hasAudio ? summary.retained : 0})`}
                step={1}
                type="number"
                value={settings.audioHoldFrames ?? ""}
                onChange={(event) => setNumber("audioHoldFrames", event.target.value)}
              />
            </label>
          ) : null}
          {ready ? (
            <>
              <p className="field-hint">Render {h3FrameDuration(frames)}. Add {h3FrameDuration(summary.netAdded)} when joined.</p>
              <p className="field-hint">
                {summary.regenerate ? `Replace the source’s last ${h3FrameDuration(summary.regenerate)} in the join. ` : ""}
                For the join, trim {summary.regenerate} frames from the source tail and {summary.retained} from the new clip’s start.
                {hasAudio ? ` Keep ${summary.audioHold} frames of source audio in the overlap.` : ""}
                Each take stores the full render.
              </p>
            </>
          ) : null}
        </>
      ) : null}
      {settings ? (
        <label>
          Save motion for the next take
          <select
            value={settings.captureTailFrames ?? ""}
            onChange={(event) => setNumber("captureTailFrames", event.target.value)}
          >
            <option value="">Auto ({autoCaptureTail} frames)</option>
            {settings.captureTailFrames != null && !captureLengths.includes(settings.captureTailFrames) ? (
              <option value={settings.captureTailFrames} disabled>{settings.captureTailFrames} frames (unavailable)</option>
            ) : null}
            <FrameOptions values={captureLengths} />
          </select>
        </label>
      ) : null}
      {linked && settings && onStartNewScene ? (
        <button className="secondary-action" onClick={onStartNewScene} type="button">
          Start a new scene
        </button>
      ) : null}
      {!linked && settings ? (
        <p className="field-hint">This clip starts a new scene. Future linked takes can reuse its scene origin and recent motion.</p>
      ) : null}
    </div>
  );
}
