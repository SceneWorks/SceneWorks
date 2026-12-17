import React from "react";
import { H3_LIGHTING_BLOCKS, h3ProtectionDefaults } from "../../minimaxH3Protection.js";
import { minimaxH3CarryLengths, minimaxH3SavedContinuity } from "../../minimaxH3Composition.js";

function TakeSelect({ assets, value, onChange, label, emptyLabel }) {
  return (
    <label>
      {label}
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="">{emptyLabel}</option>
        {value && !assets.some((asset) => asset.id === value) ? (
          <option value={value} disabled>Saved take unavailable</option>
        ) : null}
        {assets.map((asset) => (
          <option key={asset.id} value={asset.id}>{asset.displayName ?? asset.name ?? asset.id}</option>
        ))}
      </select>
    </label>
  );
}

function AnchorControls({ label, anchor, effectiveSteps, onChange }) {
  return (
    <>
      <label>
        {label}
        <select
          value={anchor?.frame ?? ""}
          onChange={(event) => onChange(event.target.value ? { frame: event.target.value, startStep: anchor?.startStep ?? 0 } : null)}
        >
          <option value="">Off</option>
          <option value="origin">Opening frame of the scene</option>
          <option value="tail">Closing frame of the scene</option>
        </select>
      </label>
      {anchor ? (
        <label>
          {label === "Front anchor" ? "Front" : "Trailing"} start after (steps)
          <input
            min={0}
            max={effectiveSteps - 1}
            type="number"
            value={anchor.startStep}
            onChange={(event) => onChange({ ...anchor, startStep: Number(event.target.value) })}
          />
        </label>
      ) : null}
    </>
  );
}

export function H3SceneControls({ assets, settings, setSettings, frames, linked, effectiveSteps, retained }) {
  const protection = settings.protection;
  const preset = protection?.preset ?? "";
  const scene = protection?.scene ?? "inherit";
  const sceneAssetId = protection?.sceneAssetId ?? "";
  const { front: defaultFront, trailing: defaultTrailing } = h3ProtectionDefaults(preset, effectiveSteps);
  const front = protection?.front === undefined ? defaultFront : protection.front;
  const trailing = protection?.trailing === undefined ? defaultTrailing : protection.trailing;
  const attention = protection?.attention;
  const endAnchor = settings.endAnchor;
  const endChoices = assets.filter((asset) => minimaxH3SavedContinuity(asset)?.headFrames >= 5);
  const endSource = endChoices.find((asset) => asset.id === endAnchor?.assetId);
  const endLengths = minimaxH3CarryLengths(frames, Math.min(
    minimaxH3SavedContinuity(endSource)?.headFrames ?? 0,
    frames - retained,
  ));

  const changeProtection = (next) => setSettings({ ...settings, protection: next });
  const editProtection = (next) => changeProtection({ ...protection, front, trailing, ...next, preset: "custom" });
  const changeScene = (nextScene, nextId = "") => {
    if (nextScene === "reset") {
      changeProtection({ ...protection, preset: undefined, scene: "reset", sceneAssetId: undefined, front: null, trailing: null, attention: null });
      return;
    }
    changeProtection({ ...protection, preset: preset || undefined, scene: nextScene, sceneAssetId: nextId || undefined });
  };
  const selectPreset = (id) => {
    if (!id) {
      changeProtection(scene === "inherit" ? undefined : { scene, ...(sceneAssetId ? { sceneAssetId } : {}) });
    } else if (id === "custom") {
      editProtection({ scene });
    } else {
      // Selecting a preset restores its anchors, delays and optional effects.
      changeProtection({ preset: id, scene, ...(sceneAssetId ? { sceneAssetId } : {}) });
    }
  };
  const changeEnd = (value) => setSettings({ ...settings, endAnchor: value });
  return (
    <>
      <label>
        Scene reference
        <select value={scene} onChange={(event) => changeScene(event.target.value)}>
          <option value="inherit">{linked ? "Inherit from source take" : "Start with this take"}</option>
          <option value="replace">Replace from a saved take</option>
          {linked || scene === "reset" ? <option value="reset">Reset appearance and keep motion</option> : null}
        </select>
      </label>
      {scene === "replace" ? (
        <TakeSelect label="Scene reference take" assets={assets} value={sceneAssetId} emptyLabel="Choose a saved take"
          onChange={(id) => changeScene("replace", id)} />
      ) : null}
      {scene === "reset" ? (
        <p className="field-hint">This take starts a new scene reference and keeps the link’s saved motion.</p>
      ) : null}
      <label>
        Scene preservation
        <select value={preset} onChange={(event) => selectPreset(event.target.value)}>
          <option value="">Off</option>
          <option value="gentle" disabled={scene === "reset" || (!linked && scene !== "replace")}>Gentle</option>
          <option value="strong" disabled={scene === "reset" || (!linked && scene !== "replace")}>Strong</option>
          <option value="custom">Custom</option>
        </select>
      </label>
      {preset === "gentle" ? <p className="field-hint">Reinforce the scene from step {front?.startStep ?? defaultFront?.startStep} of {effectiveSteps}. Recommended when the shot should turn or reframe.</p> : null}
      {preset === "strong" || trailing ? <p className="field-hint">A trailing scene anchor can hold the composition and suppress a requested turn or reframing.</p> : null}
      <details className="h3-continuity-details" open={preset === "custom" || Boolean(endAnchor) || undefined}>
        <summary>Advanced continuity</summary>
        <div className="h3-continuity-fields">
          {scene !== "reset" ? (
            <>
              <AnchorControls label="Front anchor" anchor={front} effectiveSteps={effectiveSteps} onChange={(value) => editProtection({ front: value })} />
              <AnchorControls label="Trailing anchor" anchor={trailing} effectiveSteps={effectiveSteps} onChange={(value) => editProtection({ trailing: value })} />
            </>
          ) : null}
          {linked ? (
            <label>
              Context noise
              <input type="number" min={0} max={1} step="0.05" value={protection?.contextNoise ?? 0}
                onChange={(event) => editProtection({ contextNoise: Number(event.target.value) })} />
            </label>
          ) : null}
          {linked && scene !== "reset" ? (
            <>
              <label className="checkline">
                <input type="checkbox" checked={Boolean(attention)} onChange={(event) => editProtection({
                  attention: event.target.checked ? { balance: 1 } : null,
                })} />
                Adjust scene attention
              </label>
              {attention ? (
                <>
                  <label>
                    Attention balance
                    <input type="number" min={0} step="0.1" value={attention.balance} onChange={(event) => editProtection({
                      attention: { ...attention, balance: Number(event.target.value) },
                    })} />
                  </label>
                  <fieldset className="h3-attention-blocks">
                    <legend>Attention blocks</legend>
                    <div>
                      {Array.from({ length: 50 }, (_, block) => {
                        const blocks = attention.blocks ?? H3_LIGHTING_BLOCKS;
                        return (
                          <label key={block}>
                            <input type="checkbox" checked={blocks.includes(block)} onChange={(event) => editProtection({
                              attention: {
                                ...attention,
                                blocks: event.target.checked ? [...blocks, block].sort((a, b) => a - b) : blocks.filter((value) => value !== block),
                              },
                            })} />
                            {block}
                          </label>
                        );
                      })}
                    </div>
                  </fieldset>
                </>
              ) : null}
            </>
          ) : null}
          <TakeSelect label="End anchor take" assets={endChoices} value={endAnchor?.assetId ?? ""} emptyLabel="None"
            onChange={(id) => changeEnd(id ? { assetId: id, frames: 5, audioHoldFrames: 0 } : undefined)} />
          {endAnchor ? (
            <>
              <p className="field-hint">Use the saved opening of this take at the end of the render. This can limit reframing.</p>
              <label>
                End anchor length
                <select value={endAnchor.frames} onChange={(event) => changeEnd({ ...endAnchor, frames: Number(event.target.value) })}>
                  {!endLengths.includes(endAnchor.frames) ? <option value={endAnchor.frames} disabled>{endAnchor.frames} frames (unavailable)</option> : null}
                  {endLengths.map((frames) => <option key={frames} value={frames}>{frames} frames</option>)}
                </select>
              </label>
              <label>
                End audio hold (frames)
                <input min={0} max={endAnchor.frames} step={1} type="number"
                  disabled={minimaxH3SavedContinuity(endSource)?.hasAudio === false && !(endAnchor.audioHoldFrames > 0)}
                  value={endAnchor.audioHoldFrames ?? 0}
                  onChange={(event) => changeEnd({ ...endAnchor, audioHoldFrames: Number(event.target.value) })} />
              </label>
            </>
          ) : null}
        </div>
      </details>
    </>
  );
}
