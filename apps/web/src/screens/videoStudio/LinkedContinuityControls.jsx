import React from "react";
import { LtxSceneControls } from "./LtxSceneControls.jsx";
import { H3SceneControls } from "./H3SceneControls.jsx";
import { tierLabel } from "../../quantTier.js";
import {
  MINIMAX_H3_DEFAULT_OVERLAP,
  MINIMAX_H3_FPS,
  MINIMAX_H3_NEW_CAPTURE,
  minimaxH3CarryLengths,
  minimaxH3ContinuitySummary,
  minimaxH3InitialLinkedSettings,
  minimaxH3SavedContinuity,
} from "../../minimaxH3Composition.js";

import { ltxCarryLengths, ltxContinuitySummary, ltxInitialCapture, ltxInitialLinkedSettings, ltxSavedContinuity } from "../../ltxContinuity.js";

export function linkedFrameDuration(frames, fps = MINIMAX_H3_FPS) {
  return `${frames} ${frames === 1 ? "frame" : "frames"} (${(frames / fps).toFixed(2)} s)`;
}

function FrameOptions({ values, format }) {
  return values.map((frames) => <option key={frames} value={frames}>{format(frames)}</option>);
}

export function LinkedContinuityControls({
  kind, settings, setSettings, frames, source, sceneOrigin, linkedTier, ready, onStartNewScene,
  anchorAssets = [], effectiveSteps = 50, replacementAsset, ltx = false, fps, noAudio,
  canLink = true,
}) {
  const linked = kind === "linked";
  const saved = ltx ? ltxSavedContinuity(source) : minimaxH3SavedContinuity(source);
  const hasAudio = saved?.hasAudio === true;
  const canHoldAudio = hasAudio && !noAudio;
  const summarize = (value) => ltx ? ltxContinuitySummary(value, frames, canHoldAudio) : minimaxH3ContinuitySummary(value, frames);
  const summary = settings ? summarize(settings) : null;
  const captureLengths = ltx ? ltxCarryLengths(frames) : minimaxH3CarryLengths(frames);
  const autoCaptureTail = summarize({}).captureTail;
  const overlapLengths = ltx ? ltxCarryLengths(Math.min(frames - 1, (saved?.windowFrames ?? frames) - 1, saved?.tailFrames ?? 0))
    : minimaxH3CarryLengths(frames, saved?.tailFrames);
  const duration = (value) => linkedFrameDuration(value, fps);
  const temporalStep = ltx ? 8 : 17;
  const overlap = summary?.overlap ?? MINIMAX_H3_DEFAULT_OVERLAP;
  const redrawLengths = overlapLengths.includes(overlap)
    ? Array.from({ length: Math.ceil(overlap / temporalStep) }, (_, index) => index * temporalStep)
    : [0];
  const setNumber = (key, value) => setSettings({ ...settings, [key]: value === "" ? undefined : Number(value) });
  const sceneSource = ltx ? settings?.scene?.source : settings?.protection?.scene;
  const replacedSceneId = ltx ? settings?.scene?.assetId : settings?.protection?.sceneAssetId;
  const replacedScene = anchorAssets.find((asset) => asset.id === replacedSceneId);
  const initialSettings = () => {
    if (ltx) return linked ? ltxInitialLinkedSettings(saved, frames) : ltxInitialCapture(frames);
    return linked ? minimaxH3InitialLinkedSettings(saved) : { ...MINIMAX_H3_NEW_CAPTURE };
  };
  const inheritedSceneName = saved?.sceneOriginAssetId === source?.id
    ? "Source clip"
    : sceneOrigin?.displayName ?? sceneOrigin?.name ?? "Original scene saved with this take";
  const sceneName = sceneSource === "reset"
    ? "New scene from this take"
    : sceneSource === "replace"
      ? replacedScene?.displayName ?? replacedScene?.name ?? "Choose a replacement take"
      : inheritedSceneName;
  return (
    <div className="studio-field span-2 video-checkline-field">
      <label className="checkline">
        <input
          checked={Boolean(settings)}
          disabled={linked && (!saved || !canLink) && !settings}
          onChange={(event) => setSettings(event.target.checked ? initialSettings() : null)}
          type="checkbox"
        />
        {linked ? "Use linked continuation" : "Save continuity for linked clips"}
      </label>
      {linked && !saved && !settings && source ? (
        <p className="field-hint">This clip has no saved continuity. Use ordinary Extend or render a clip with continuity enabled.</p>
      ) : null}
      {linked && settings && saved ? (
        <>
          <p className="field-hint">
            Source take: {source.displayName ?? source.name ?? "Selected clip"} · Scene origin: {sceneName}
            {linkedTier ? ` · Model tier: ${tierLabel(linkedTier)}` : ""}
            {ltx ? ` · ${fps} fps` : ""}
          </p>
          <label>
            Motion overlap
            <select
              value={overlapLengths.includes(overlap) ? overlap : ""}
              onChange={(event) => setNumber("overlapFrames", event.target.value)}
            >
              {!overlapLengths.includes(overlap) ? <option value="" disabled>{overlap} frames (unavailable)</option> : null}
              <FrameOptions values={overlapLengths} format={duration} />
            </select>
          </label>
          <label>
            Regenerate overlap
            <select
              value={redrawLengths.includes(summary.regenerate) ? summary.regenerate : ""}
              onChange={(event) => setNumber("regenerateFrames", event.target.value)}
            >
              {!redrawLengths.includes(summary.regenerate) ? <option value="" disabled>{summary.regenerate} frames (unavailable)</option> : null}
              <FrameOptions values={redrawLengths} format={(value) => value === 0 ? "None" : duration(value)} />
            </select>
          </label>
          {!hasAudio ? <p className="field-hint">The source has no saved audio. The joined source span stays silent.</p> : null}
          {noAudio ? <p className="field-hint">The new take will be silent.</p> : null}
          {canHoldAudio || summary.audioHold > 0 ? (
            <label>
              Audio hold (frames)
              <input
                min={0}
                max={overlap}
                placeholder={`Auto (${canHoldAudio ? summary.retained : 0})`}
                step={1}
                type="number"
                value={settings.audioHoldFrames ?? ""}
                onChange={(event) => setNumber("audioHoldFrames", event.target.value)}
              />
            </label>
          ) : null}
          {ready ? (
            <>
              <p className="field-hint">Render {duration(frames)}. Add {duration(summary.netAdded)} when joined.</p>
              <p className="field-hint">
                {summary.regenerate ? `Replace the source’s last ${duration(summary.regenerate)} in the join. ` : ""}
                For the join, trim {summary.regenerate} frames from the source tail and {summary.retained} from the new clip’s start.
                {canHoldAudio ? ` Keep ${summary.audioHold} frames of source audio in the overlap.` : ""}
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
            <FrameOptions values={captureLengths} format={duration} />
          </select>
        </label>
      ) : null}
      {settings ? (
        <>
          <label>
            Save opening for future end anchors
            <select value={settings.captureHeadFrames ?? ""} onChange={(event) => setNumber("captureHeadFrames", event.target.value)}>
              <option value="">Off</option>
              {settings.captureHeadFrames != null && !captureLengths.includes(settings.captureHeadFrames) ? (
                <option value={settings.captureHeadFrames} disabled>{settings.captureHeadFrames} frames (unavailable)</option>
              ) : null}
              <FrameOptions values={captureLengths} format={duration} />
            </select>
          </label>
          {ltx ? <LtxSceneControls assets={anchorAssets} settings={settings} setSettings={setSettings} frames={frames}
            linked={linked} retained={linked ? summary.retained : 0} noAudio={noAudio} />
            : <H3SceneControls assets={anchorAssets} settings={settings} setSettings={setSettings} frames={frames}
              linked={linked} effectiveSteps={effectiveSteps} retained={linked ? summary.retained : 0} />}
        </>
      ) : null}
      {settings?.replacesAssetId ? (
        <p className="field-hint">
          Regenerating {replacementAsset?.displayName ?? replacementAsset?.name ?? "a saved take"} as a new branch.
          {" "}<button className="secondary-action" type="button" onClick={() => setSettings({ ...settings, replacesAssetId: undefined })}>
            Clear replacement
          </button>
        </p>
      ) : null}
      {linked && settings && onStartNewScene ? (
        <button className="secondary-action" onClick={onStartNewScene} type="button">
          Start a new scene
        </button>
      ) : null}
      {!linked && settings ? (
        <p className="field-hint">
          {ltx && ready ? `Render ${duration(frames)}. ` : ""}
          Future linked takes can use this take’s saved scene reference and motion.
        </p>
      ) : null}
    </div>
  );
}
