import React, { useState } from "react";
import { MOSS_ENHANCER_DEFAULTS } from "../../mossPromptEnhancer.js";
import { MOSS_ENHANCER_SYSTEM_PROMPT } from "../../mossPromptEnhancerText.js";

// MOSS-Image's in-job enhancer: the same Qwen3.5-9B that encodes the prompt first rewrites it into
// a finished-image caption (ComfyUI's MOSS TextGenerate stage). Every knob is editable; the
// defaults are ComfyUI's. Empty fields send nothing, so the engine default applies.
export function MossPromptEnhancerControls({ value = {}, disabled, onChange }) {
  const set = (key, next) => {
    const updated = { ...value };
    if (next === undefined || next === null || next === "") delete updated[key];
    else updated[key] = next;
    onChange(updated);
  };
  const recorded = Array.isArray(value.captions) && value.captions.length > 0;
  const systemPrompt = value.system_prompt ?? MOSS_ENHANCER_SYSTEM_PROMPT;
  return <div className="span-full moss-prompt-enhancer">
    <label className="span-full">System prompt
      <textarea disabled={disabled} rows={6} value={systemPrompt}
        onChange={(event) => {
          // "" is meaningful: the engine then sends no system turn. Only the default text is unset.
          const { system_prompt: _previous, ...rest } = value;
          onChange(event.target.value === MOSS_ENHANCER_SYSTEM_PROMPT ? rest : { ...rest, system_prompt: event.target.value });
        }} />
    </label>
    <span className="field-hint span-full">Empty sends no system turn. <button type="button" className="link-button" disabled={disabled || value.system_prompt === undefined} onClick={() => set("system_prompt", undefined)}>Restore the MOSS default</button></span>
    <label className="checkline"><input disabled={disabled} type="checkbox" checked={value.sampling ?? MOSS_ENHANCER_DEFAULTS.sampling} onChange={(event) => set("sampling", event.target.checked === MOSS_ENHANCER_DEFAULTS.sampling ? undefined : event.target.checked)} />Sample (off: greedy)</label>
    <label className="checkline"><input disabled={disabled} type="checkbox" checked={value.thinking ?? MOSS_ENHANCER_DEFAULTS.thinking} onChange={(event) => set("thinking", event.target.checked === MOSS_ENHANCER_DEFAULTS.thinking ? undefined : event.target.checked)} />Thinking</label>
    <NumberField label="Temperature" disabled={disabled} min={0} max={2} placeholder={MOSS_ENHANCER_DEFAULTS.temperature} value={value.temperature} onChange={(next) => set("temperature", next)} />
    <NumberField label="Maximum new tokens" disabled={disabled} min={1} max={32768} step={1} placeholder={MOSS_ENHANCER_DEFAULTS.max_tokens} value={value.max_tokens} onChange={(next) => set("max_tokens", next)} />
    <NumberField label="Top-k" disabled={disabled} min={0} step={1} placeholder={MOSS_ENHANCER_DEFAULTS.top_k} value={value.top_k} onChange={(next) => set("top_k", next)} />
    <NumberField label="Top-p" disabled={disabled} min={0} max={1} placeholder={MOSS_ENHANCER_DEFAULTS.top_p} value={value.top_p} onChange={(next) => set("top_p", next)} />
    <NumberField label="Min-p" disabled={disabled} min={0} max={1} placeholder={MOSS_ENHANCER_DEFAULTS.min_p} value={value.min_p} onChange={(next) => set("min_p", next)} />
    <NumberField label="Repetition penalty" disabled={disabled} min={0} placeholder={MOSS_ENHANCER_DEFAULTS.repetition_penalty} value={value.repetition_penalty} onChange={(next) => set("repetition_penalty", next)} />
    <NumberField label="Presence penalty" disabled={disabled} placeholder={MOSS_ENHANCER_DEFAULTS.presence_penalty} value={value.presence_penalty} onChange={(next) => set("presence_penalty", next)} />
    <NumberField label="Caption seed" disabled={disabled} min={0} step={1} placeholder="image seed" value={value.seed} onChange={(next) => set("seed", next)} />
    {recorded ? <span className="field-hint span-full" role="status">
      Replaying a recorded caption: it is encoded as recorded while the prompt is unchanged. <button type="button" className="link-button" disabled={disabled} onClick={() => { const { captions: _captions, recorded_prompt: _prompt, ...rest } = value; onChange(rest); }}>Write a new caption</button>
    </span> : null}
  </div>;
}

// Keep what is typed and send only finished numbers ("" while typing ".5" must not become 0).
function NumberField({ label, value, onChange, step = "any", ...props }) {
  const [draft, setDraft] = useState(null);
  return <label>{label}<input {...props} type="number" step={step} value={draft ?? value ?? ""} onBlur={() => setDraft(null)} onChange={(event) => {
    const text = event.target.value;
    setDraft(text);
    if (text === "") onChange(undefined);
    else if (Number.isFinite(Number(text))) onChange(Number(text));
  }} /></label>;
}
