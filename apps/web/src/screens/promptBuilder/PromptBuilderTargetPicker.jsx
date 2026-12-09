import React, { useEffect, useId, useMemo, useState } from "react";
import { Modal } from "../../components/Modal.jsx";
import { useAppContext } from "../../context/AppContext.js";
import {
  advancedLastSelection,
  promptBuilderTargets,
  simpleLastSelection,
} from "./promptBuilderTargets.js";
import "./PromptBuilderTargetPicker.css";

// SW-7473 (E5): the main-navigation entry's first question — which studio gets the prompt, and
// which of that studio's models it is for. Each studio starts on the model it last had selected.
// `onChoose({ view, label, model })` receives the picked studio and the full model entry.
//
// `shell` is "advanced" or "simple". The Simple shell passes its live `studioState` store, which is
// where its studios keep their last selection.
export function PromptBuilderTargetPicker({ shell, studioState = null, onChoose, onClose }) {
  const {
    imageModels = [],
    videoModels = [],
    macCapabilities,
    activeProject,
    ensureCatalogDomains,
    modelCatalogStatus,
  } = useAppContext();
  const workspaceId = activeProject?.id ?? null;
  // The picker opens over any page, and not every page loads the model catalog.
  useEffect(() => {
    ensureCatalogDomains?.(["models"]);
  }, [ensureCatalogDomains]);
  const catalogLoading = modelCatalogStatus === "idle" || modelCatalogStatus === "loading";
  const targets = useMemo(
    () => promptBuilderTargets(shell, {
      imageModels,
      videoModels,
      caps: macCapabilities,
      lastSelection: shell === "simple" ? simpleLastSelection(studioState) : advancedLastSelection(workspaceId),
    }),
    [shell, imageModels, videoModels, macCapabilities, studioState, workspaceId],
  );
  const [view, setView] = useState(() => targets[0]?.view ?? "");
  // Only the picks the user changed; everything else follows the studio's own last selection.
  const [modelByView, setModelByView] = useState({});
  const ids = useId();
  const titleId = `${ids}-title`;
  const modelFieldId = `${ids}-model`;

  const target = targets.find((entry) => entry.view === view) ?? targets[0] ?? null;
  const pickedModelId = target ? modelByView[target.view] ?? target.defaultModelId : "";
  const model = target?.models.find((entry) => entry.id === pickedModelId) ?? null;

  const open = (event) => {
    event.preventDefault();
    if (!target || !model) return;
    onChoose({ view: target.view, label: target.label, model });
  };

  return (
    <Modal className="discard-confirm-modal prompt-builder-target" labelledBy={titleId} onClose={onClose}>
      <form className="prompt-builder-target-form" onSubmit={open}>
        <h2 className="discard-confirm-title" id={titleId}>Prompt Builder</h2>
        <p className="discard-confirm-body">Choose the studio that gets the prompt, and the model it is for.</p>
        <fieldset className="prompt-builder-target-studios">
          <legend>Studio</legend>
          {targets.map((entry) => (
            <label key={entry.view}>
              <input
                checked={entry.view === target?.view}
                name={`${ids}-studio`}
                onChange={() => setView(entry.view)}
                type="radio"
                value={entry.view}
              />
              {entry.label}
            </label>
          ))}
        </fieldset>
        <label className="prompt-builder-target-model" htmlFor={modelFieldId}>Model</label>
        <select
          disabled={!target?.models.length}
          id={modelFieldId}
          onChange={(event) => setModelByView((current) => ({ ...current, [target.view]: event.target.value }))}
          value={model?.id ?? ""}
        >
          {target?.models.length ? null : <option value="">{catalogLoading ? "Loading models…" : "No model available"}</option>}
          {target?.models.map((entry) => (
            <option key={entry.id} value={entry.id}>{entry.name ?? entry.id}</option>
          ))}
        </select>
        {target && !target.models.length && !catalogLoading ? (
          <p className="prompt-builder-target-note" role="status">
            {target.label} has no model ready for the Prompt Builder. Download one in Models first.
          </p>
        ) : null}
        <div className="discard-confirm-actions">
          <button onClick={onClose} type="button">Cancel</button>
          <button className="primary-action" disabled={!model} type="submit">Open Prompt Builder</button>
        </div>
      </form>
    </Modal>
  );
}
