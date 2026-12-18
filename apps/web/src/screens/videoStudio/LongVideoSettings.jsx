import React, { useState } from "react";
import { LTX23_CONTINUITY_MODEL } from "../../ltxContinuity.js";
import {
  MAX_VIDEO_TIMELINE_FRAMES, formatVideoWindowDuration,
  newVideoWindows, videoWindowAt, videoWindowsProfile, videoWindowsRunSettings,
} from "../../videoWindows.js";
import { VideoWindowEditor } from "./VideoWindowEditor.jsx";

export function LongVideoSettings({ settings, onChange, eligible, plan, steps, model }) {
  const profile = videoWindowsProfile(model);
  const stageSteps = profile.steps ?? steps;
  const ltx = model === LTX23_CONTINUITY_MODEL;
  const [windowIndex, setWindowIndex] = useState(0);
  const [lateStep, setLateStep] = useState(1);
  const selected = Math.min(settings?.pauseAfterWindow ?? windowIndex, (plan?.count ?? 1) - 1);
  const last = plan ? videoWindowAt(plan, plan.count - 1) : null;
  const windowFrames = settings?.windowFrames ?? profile.windowFrames;
  const overlapFrames = settings?.overlapFrames ?? profile.overlapFrames;
  const overlapOptions = profile.overlaps.filter((frames) => frames < windowFrames);
  const edit = (field, value) => onChange({ ...settings, [field]: value });
  const numeric = (event) => event.target.value === "" ? "" : Number(event.target.value);
  const activePause = settings?.pauseAfterWindow != null ? "window"
    : settings?.pauseAfterBlendStep != null ? "blend" : "none";
  const selectPause = (mode) => onChange(videoWindowsRunSettings(settings,
    mode === "window" ? { window: selected } : mode === "blend" ? { blend: lateStep } : null));

  return (
    <section className="video-long-settings span-full" aria-label="Continuous video settings">
      <label className="checkline">
        <input type="checkbox" checked={Boolean(settings)} disabled={!eligible && !settings}
          onChange={(event) => onChange(event.target.checked ? newVideoWindows(model) : null)} />
        Continuous video
      </label>
      {settings && eligible ? (
        <>
          <div className="video-window-fields">
            <label className="studio-field">
              Total duration (frames)
              <input type="number" min={1} max={MAX_VIDEO_TIMELINE_FRAMES} step={1}
                value={settings.totalFrames} onChange={(event) => edit("totalFrames", numeric(event))} />
            </label>
            <label className="studio-field">
              Window length
              <select value={windowFrames} onChange={(event) => edit("windowFrames", Number(event.target.value))}>
                {!profile.windowLengths.includes(windowFrames) ? <option value={windowFrames} disabled>{windowFrames} frames (unavailable)</option> : null}
                {profile.windowLengths.map((frames) => <option key={frames} value={frames}>{frames} {frames === 1 ? "frame" : "frames"}</option>)}
              </select>
            </label>
            <label className="studio-field">
              Window overlap
              <select value={overlapFrames} onChange={(event) => edit("overlapFrames", Number(event.target.value))}>
                {!overlapOptions.includes(overlapFrames) ? <option value={overlapFrames} disabled>{overlapFrames} frames (unavailable)</option> : null}
                {overlapOptions.map((frames) => <option key={frames} value={frames}>{frames} {frames === 1 ? "frame" : "frames"}</option>)}
              </select>
            </label>
          </div>
          {plan ? <p className="field-hint">
            {plan.totalFrames.toLocaleString()} frames · {formatVideoWindowDuration(plan.totalFrames, plan.fps)} at {plan.fps} fps · {plan.count.toLocaleString()} windows.
            {" "}{plan.audioSampleCount ? `${plan.audioSampleCount.toLocaleString()} audio samples at ${plan.audioRate / 1000} kHz.` : "No audio track."}
            {last && last.start + last.physicalFrames > plan.totalFrames ? " Trims the last window to the planned ending." : ""}
          </p> : null}
          {plan ? <VideoWindowEditor settings={settings} onChange={onChange} count={plan.count} windowIndex={selected}
            onSelectWindow={(index) => {
              setWindowIndex(index);
              if (activePause === "window") onChange(videoWindowsRunSettings(settings, { window: index }));
            }} plan={plan} /> : null}
          <details className="h3-continuity-details">
            <summary>Handoff and blending</summary>
            <div className="video-window-fields">
              <label className="studio-field">
                {ltx ? "Stage 1 handoff after steps" : "Handoff after steps"}
                <input type="number" min={1} max={stageSteps - 1} step={1} value={settings.handoffStep ?? ""}
                  placeholder={`Auto (${profile.handoff(stageSteps)})`}
                  onChange={(event) => edit("handoffStep", event.target.value === "" ? undefined : numeric(event))} />
              </label>
              <label className="studio-field">
                Blend curve
                <select value={settings.blend ?? "linear"} onChange={(event) => edit("blend", event.target.value)}>
                  <option value="linear">Linear</option>
                  <option value="uniform">Uniform</option>
                  <option value="cosine">Cosine</option>
                </select>
              </label>
              <label className="studio-field">
                Blend strength
                <input type="number" min={0} max={1} step="0.05" value={settings.blendStrength ?? 1}
                  onChange={(event) => edit("blendStrength", numeric(event))} />
              </label>
              <label className="studio-field">
                Master seed
                <input inputMode="numeric" maxLength={20} value={settings.seed ?? ""} placeholder="Use the main seed or 1"
                  onChange={(event) => edit("seed", event.target.value)} />
              </label>
              {ltx ? <p className="field-hint">
                Stage 2 hands off after {Math.min(settings.handoffStep ?? profile.handoff(stageSteps), 2)} steps.
                Both stages use the fixed Distilled schedule and opening scene.
              </p> : <label className="checkline">
                <input type="checkbox" checked={settings.preserveScene !== false}
                  onChange={(event) => edit("preserveScene", event.target.checked)} />
                Preserve the opening scene at handoff
              </label>}
            </div>
          </details>
          <label className="studio-field">
            Render through
            <select value={activePause} onChange={(event) => selectPause(event.target.value)}>
              <option value="none">Final video</option>
              <option value="window">Review the selected window</option>
              <option value="blend">Pause after a blended step</option>
            </select>
          </label>
          {activePause === "window" ? <p className="field-hint">Pause at window {settings.pauseAfterWindow + 1}. The preview is local to that window, before blending.</p> : null}
          {activePause === "blend" ? (
            <label className="studio-field">
              Pause after blended steps
              <input type="number" step={1} min={1} max={profile.lateSteps(stageSteps, plan?.handoffStep ?? profile.handoff(stageSteps))}
                value={settings.pauseAfterBlendStep ?? lateStep}
                onChange={(event) => {
                  const value = numeric(event);
                  setLateStep(value);
                  onChange(videoWindowsRunSettings(settings, { blend: value }));
                }} />
            </label>
          ) : null}
        </>
      ) : null}
    </section>
  );
}
