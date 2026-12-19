import React from "react";
import { ltxCarryLengths, ltxSavedContinuity, LTX23_SCENE_STRENGTH } from "../../ltxContinuity.js";

function assetLabel(asset) {
  return asset.displayName ?? asset.name ?? "Saved take";
}

export function LtxSceneControls({ assets, settings, setSettings, frames, linked, retained, noAudio }) {
  const { scene, endAnchor } = settings;
  const sceneSource = scene?.source ?? "inherit";
  const haveReference = sceneSource === "replace" || (sceneSource === "inherit" && linked);
  const headAssets = assets.filter((asset) => ltxSavedContinuity(asset)?.headFrames > 0);
  const head = ltxSavedContinuity(headAssets.find((asset) => asset.id === endAnchor?.assetId));
  const heldRows = linked ? (retained - 1) / 8 + 1 : 0;
  const sceneRow = linked && scene?.strength > 0 ? ((settings.overlapFrames ?? 25) - 1) / 8 + 1 : 0;
  const headLimit = Math.min(head?.headFrames ?? 0, frames - 8 * (Math.max(heldRows, sceneRow) + 1));
  const endLengths = ltxCarryLengths(headLimit);
  const canHoldEndAudio = head?.hasAudio && !noAudio;
  const setScene = (next) => setSettings({ ...settings, scene: next });
  const setEnd = (next) => setSettings({ ...settings, endAnchor: next });

  return (
    <details className="h3-continuity-details">
      <summary>Scene protection and end anchor</summary>
      <div className="video-window-fields">
        <label className="studio-field">
          Scene reference
          <select value={sceneSource} onChange={(event) => {
            const source = event.target.value;
            setScene(source === "reset" || (source === "inherit" && !linked) ? { source, strength: 0 }
              : { source, strength: scene?.strength || (source === "replace" ? LTX23_SCENE_STRENGTH : 0) });
          }}>
            <option value="inherit">{linked ? "Inherit the saved scene" : "Save this take as the scene"}</option>
            <option value="replace">Choose a different saved scene</option>
            {linked ? <option value="reset">Reset scene and keep motion</option> : null}
          </select>
        </label>
        {sceneSource === "replace" ? (
          <label className="studio-field">
            Saved scene take
            <select value={scene?.assetId ?? ""} onChange={(event) => setScene({ ...scene, assetId: event.target.value || undefined })}>
              <option value="">Choose a take</option>
              {scene?.assetId && !assets.some((asset) => asset.id === scene.assetId)
                ? <option value={scene.assetId} disabled>Saved scene unavailable</option> : null}
              {assets.map((asset) => <option key={asset.id} value={asset.id}>{assetLabel(asset)}</option>)}
            </select>
          </label>
        ) : null}
        {haveReference ? (
          <>
            <label className="studio-field">
              Scene preservation
              <select value={scene?.strength === LTX23_SCENE_STRENGTH ? "light" : (scene?.strength ?? 0) === 0 ? "off" : "custom"}
                onChange={(event) => setScene({ ...scene, source: sceneSource, strength: event.target.value === "off" ? 0 : event.target.value === "light" ? LTX23_SCENE_STRENGTH : 0.5 })}>
                <option value="off">Off</option>
                <option value="light">Light</option>
                <option value="custom">Custom</option>
              </select>
            </label>
            <label className="studio-field">
              Scene strength
              <input type="number" min={0} max={1} step="any" value={scene?.strength ?? 0}
                onChange={(event) => setScene({ ...scene, source: sceneSource, strength: Number(event.target.value) })} />
            </label>
            <p className="field-hint">The saved scene guides the first new part of the take after the motion overlap.</p>
          </>
        ) : null}
        <label className="studio-field">
          End anchor take
          <select value={endAnchor?.assetId ?? ""} onChange={(event) => {
            const assetId = event.target.value;
            setEnd(assetId ? { assetId, frames: 1, audioHoldFrames: 0 } : undefined);
          }}>
            <option value="">Off</option>
            {endAnchor && !headAssets.some((asset) => asset.id === endAnchor.assetId)
              ? <option value={endAnchor.assetId} disabled>Saved opening unavailable</option> : null}
            {headAssets.map((asset) => <option key={asset.id} value={asset.id}>{assetLabel(asset)}</option>)}
          </select>
        </label>
        {endAnchor ? (
          <>
            <label className="studio-field">
              End hold (frames)
              <select value={endAnchor.frames} onChange={(event) => setEnd({ ...endAnchor, frames: Number(event.target.value) })}>
                {!endLengths.includes(endAnchor.frames) ? <option value={endAnchor.frames} disabled>{endAnchor.frames} (unavailable)</option> : null}
                {endLengths.map((value) => <option key={value} value={value}>{value}</option>)}
              </select>
            </label>
            {canHoldEndAudio || endAnchor.audioHoldFrames > 0 ? (
              <label className="studio-field">
                End audio hold (frames)
                <input type="number" min={0} max={endAnchor.frames} step={1} value={endAnchor.audioHoldFrames ?? 0}
                  onChange={(event) => setEnd({ ...endAnchor, audioHoldFrames: Number(event.target.value) })} />
              </label>
            ) : null}
          </>
        ) : null}
      </div>
    </details>
  );
}
