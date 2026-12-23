import React from "react";
import { InfoTip } from "./InfoTip.jsx";
import { GeneratedOptionDisclosure } from "../optionPanels/GeneratedOptionControl.jsx";

// The Perturbed-Attention Guidance (PAG) control, shared by Image Studio and the Image Editor.
// `value` is the draft (`pagDefaults()`), `onChange` takes an updater, and `capability` is `model.pag`.
export function PagControl({ value: pag, onChange: setPag, capability: pagCapability, error: pagError }) {
  return (
    <div className="pag-controls span-full">
      <label>
        <span className="field-label">
          PAG scale
          <InfoTip help="image-model-settings#perturbed-attention-guidance" label="About PAG scale">
            {`Recommended: ${pagCapability.recommendedScale} · default blocks [${pagCapability.defaultLayers.join(", ")}] · window [${pagCapability.defaultStart}, ${pagCapability.defaultStop})`}
          </InfoTip>
        </span>
        <input
          aria-label="PAG scale"
          onChange={(event) => setPag((current) => ({ ...current, scale: event.target.value }))}
          placeholder="0 (Off)"
          step="any"
          type="number"
          value={pag.scale}
        />
        {pagError ? <span className="field-hint" role="alert">{pagError}</span> : null}
      </label>
      <GeneratedOptionDisclosure className="pag-advanced" summary="Advanced PAG overrides">
        <div className="pag-advanced-grid">
          <label>
            PAG blocks
            <input
              aria-label="PAG blocks"
              onChange={(event) => setPag((current) => ({ ...current, layers: event.target.value }))}
              placeholder={`Default (${pagCapability.defaultLayers.join(", ")})`}
              type="text"
              value={pag.layers}
            />
            <span className="field-hint">
              {`0..${pagCapability.numBlocks - 1} (${pagCapability.blockDomain})`}
            </span>
          </label>
          <label>
            PAG adaptive scale
            <input
              aria-label="PAG adaptive scale"
              onChange={(event) => setPag((current) => ({ ...current, adaptiveScale: event.target.value }))}
              placeholder="0"
              step="any"
              type="number"
              value={pag.adaptiveScale}
            />
          </label>
          <label>
            PAG window start
            <input
              aria-label="PAG window start"
              onChange={(event) => setPag((current) => ({ ...current, start: event.target.value }))}
              placeholder={String(pagCapability.defaultStart)}
              step="any"
              type="number"
              value={pag.start}
            />
          </label>
          <label>
            PAG window stop
            <input
              aria-label="PAG window stop"
              onChange={(event) => setPag((current) => ({ ...current, stop: event.target.value }))}
              placeholder={String(pagCapability.defaultStop)}
              step="any"
              type="number"
              value={pag.stop}
            />
          </label>
        </div>
      </GeneratedOptionDisclosure>
    </div>
  );
}
