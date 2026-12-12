import React, { useEffect, useId, useMemo, useState } from "react";
import { Modal } from "../../components/Modal.jsx";
import { useAppContext } from "../../context/AppContext.js";
import {
  advancedLastSelection,
  promptBuilderTargets,
  simpleLastSelection,
} from "./promptBuilderTargets.js";
import "./PromptBuilderTargetPicker.css";

// The catalogs the picker reads, per shell. The Simple UI has no Character Studio.
// Two constants rather than a map keyed by shell name: workflow_share.rs reads any `advanced` key
// as a job's advanced-settings map, and this is not one.
const ADVANCED_SHELL_CATALOGS = Object.freeze(["models", "characters"]);
const SIMPLE_SHELL_CATALOGS = Object.freeze(["models"]);
const CATALOG_NAMES = { models: "model list", characters: "character list" };
// No project means no characters, not a failed load.
const catalogLoaded = (result) => result?.ok === true || result?.reason === "missing-project";

// SW-7473 (E5): the main-navigation entry's first question — which studio gets the prompt, and
// which of that studio's models it is for. Each studio starts on the model it last had selected.
// `onChoose({ view, studio, label, model, batch, batchText, batchList })` receives the picked studio, the full
// model entry, and whether that studio runs a Batch Roulette and its current batch list (SW-7478).
//
// `shell` is "advanced" or "simple". The Simple shell passes its live `studioState` store, which is
// where its studios keep their last selection.
export function PromptBuilderTargetPicker({ shell, studioState = null, onChoose, onClose }) {
  const {
    imageModels = [],
    videoModels = [],
    characters = [],
    macCapabilities,
    activeProject,
    ensureCatalogDomains,
    heldCatalogDomains,
    holdCatalogDomains,
  } = useAppContext();
  const workspaceId = activeProject?.id ?? null;
  const catalogDomains = shell === "advanced" ? ADVANCED_SHELL_CATALOGS : SIMPLE_SHELL_CATALOGS;
  // The picker opens over any page, and not every page keeps these catalogs loaded: hold them
  // while it is open, and load them once the hold is in place.
  useEffect(() => holdCatalogDomains?.(catalogDomains), [holdCatalogDomains, catalogDomains]);
  const held = !holdCatalogDomains || heldCatalogDomains === catalogDomains;
  const [attempt, setAttempt] = useState(0);
  // Per catalog: absent while loading, then true (loaded) or false (failed).
  const [loaded, setLoaded] = useState({});
  useEffect(() => {
    if (!held || !ensureCatalogDomains) return undefined;
    let current = true;
    ensureCatalogDomains(catalogDomains).then((results) => {
      if (!current) return;
      setLoaded(Object.fromEntries(catalogDomains.map((domain, index) => [domain, catalogLoaded(results[index])])));
    });
    return () => {
      current = false;
    };
  }, [held, attempt, ensureCatalogDomains, catalogDomains]);
  const retry = () => {
    setLoaded({});
    setAttempt((count) => count + 1);
  };
  const tracksLoads = Boolean(ensureCatalogDomains);
  const modelsLoading = tracksLoads && loaded.models === undefined;
  const failedCatalogs = catalogDomains.filter((domain) => loaded[domain] === false);

  const targets = useMemo(
    () => promptBuilderTargets(shell, {
      imageModels,
      videoModels,
      caps: macCapabilities,
      lastSelection: shell === "simple" ? simpleLastSelection(studioState) : advancedLastSelection(workspaceId),
    }),
    [shell, imageModels, videoModels, macCapabilities, studioState, workspaceId],
  );
  // Why a studio cannot take a prompt right now, or null when it can. Character Studio writes the
  // prompt into a character's Test tab, so it needs a character.
  const unavailable = (entry) => {
    if (entry.view !== "Characters" || !tracksLoads) return null;
    if (loaded.characters === undefined) return "Loading characters…";
    if (!loaded.characters) return "Characters did not load.";
    return characters.length ? null : "Create a character first.";
  };
  const [view, setView] = useState(null);
  // Only the picks the user changed; everything else follows the studio's own last selection.
  const [modelByView, setModelByView] = useState({});
  const ids = useId();
  const titleId = `${ids}-title`;
  const modelFieldId = `${ids}-model`;

  // The chosen studio while it can take a prompt, otherwise the first one that can.
  const target = targets.find((entry) => entry.view === view && !unavailable(entry))
    ?? targets.find((entry) => !unavailable(entry))
    ?? null;
  const pickedModelId = target ? modelByView[target.view] ?? target.defaultModelId : "";
  const model = target?.models.find((entry) => entry.id === pickedModelId) ?? null;

  const open = (event) => {
    event.preventDefault();
    if (!target || !model) return;
    onChoose({ view: target.view, studio: target.studio, label: target.label, model, batch: target.batch, batchText: target.batchText, batchList: target.batchList });
  };

  return (
    <Modal className="discard-confirm-modal prompt-builder-target" help="prompt-builder#studio-and-model" labelledBy={titleId} onClose={onClose}>
      <form className="prompt-builder-target-form" onSubmit={open}>
        <h2 className="discard-confirm-title" id={titleId}>Prompt Builder</h2>
        <p className="discard-confirm-body">Choose the studio that gets the prompt, and the model it is for.</p>
        <fieldset className="prompt-builder-target-studios">
          <legend>Studio</legend>
          {targets.map((entry) => {
            const reason = unavailable(entry);
            const reasonId = `${ids}-${entry.view}-reason`;
            return (
              <span className="prompt-builder-target-studio" key={entry.view}>
                <label>
                  <input
                    aria-describedby={reason ? reasonId : undefined}
                    checked={entry.view === target?.view}
                    disabled={Boolean(reason)}
                    name={`${ids}-studio`}
                    onChange={() => setView(entry.view)}
                    type="radio"
                    value={entry.view}
                  />
                  {entry.label}
                </label>
                {reason ? <small id={reasonId}>{reason}</small> : null}
              </span>
            );
          })}
        </fieldset>
        <label className="prompt-builder-target-model" htmlFor={modelFieldId}>Model</label>
        <select
          disabled={!target?.models.length}
          id={modelFieldId}
          onChange={(event) => setModelByView((current) => ({ ...current, [target.view]: event.target.value }))}
          value={model?.id ?? ""}
        >
          {target?.models.length ? null : (
            <option value="">{modelsLoading ? "Loading models…" : "No model available"}</option>
          )}
          {target?.models.map((entry) => (
            <option key={entry.id} value={entry.id}>{entry.name ?? entry.id}</option>
          ))}
        </select>
        {failedCatalogs.length ? (
          <p className="prompt-builder-target-note" role="alert">
            The {failedCatalogs.map((domain) => CATALOG_NAMES[domain]).join(" and ")} did not load.{" "}
            <button className="link-button" onClick={retry} type="button">Try again</button>
          </p>
        ) : target && !target.models.length && !modelsLoading ? (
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
