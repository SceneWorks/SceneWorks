import React, { useMemo } from "react";
import { useAppContext } from "../context/AppContext.js";
import { useRefModCatalog } from "../hooks/useRefModCatalog.js";
import { completedRefModJobsKey } from "../refMods.js";
import { DEFAULT_REF_MOD_STRENGTH } from "../videoModelLimits.js";

// Saved MiniMax-H3 RefMod picker for Video Studio (SW-6056). Deliberately separate from the LoRA
// picker: a RefMod is reference conditioning from its own catalog (GET /api/v1/ref-mods), applied as
// `refModIds: [{ id, strength }]`. Rendered only where the model declares `limits.maxRefMods`.
export function RefModPicker({ selections, onChange, cap }) {
  const { token, jobs = [], setActiveView } = useAppContext();
  const refreshKey = completedRefModJobsKey(jobs);
  const { refMods, status, error } = useRefModCatalog({ token, refreshKey });
  const byId = useMemo(() => new Map(refMods.map((refMod) => [refMod.id, refMod])), [refMods]);
  const selectedIds = new Set(selections.map((entry) => entry.id));
  const available = refMods.filter(
    (refMod) => refMod.installState === "installed" && !selectedIds.has(refMod.id),
  );
  const atCap = selections.length >= cap;

  function add(id) {
    if (!id || selectedIds.has(id) || atCap) return;
    onChange([...selections, { id, strength: DEFAULT_REF_MOD_STRENGTH }]);
  }
  function setStrength(id, strength) {
    onChange(selections.map((entry) => (entry.id === id ? { ...entry, strength } : entry)));
  }
  function remove(id) {
    onChange(selections.filter((entry) => entry.id !== id));
  }

  return (
    <div className="refmod-picker" aria-label="RefMods">
      <div className="asset-picker-head">
        <span className="asset-picker-label">RefMods</span>
        <select
          aria-label="Add a RefMod"
          disabled={atCap || status !== "ready" || !available.length}
          onChange={(event) => add(event.target.value)}
          value=""
        >
          <option value="">
            {atCap ? `Up to ${cap} RefMods` : available.length ? "Add a saved RefMod…" : "No other saved RefMods"}
          </option>
          {available.map((refMod) => (
            <option key={refMod.id} value={refMod.id}>
              {refMod.name || refMod.id}
              {Number.isFinite(refMod.tokenCount) ? ` (${refMod.tokenCount.toLocaleString()} tokens)` : ""}
            </option>
          ))}
        </select>
      </div>
      {status === "error" ? <p className="inline-warning">{error}</p> : null}
      {selections.length ? (
        <ul className="refmod-selection-list">
          {selections.map((entry) => {
            const refMod = byId.get(entry.id);
            const missing = status === "ready" && (!refMod || refMod.installState !== "installed");
            return (
              <li key={entry.id} className="refmod-selection">
                <span className="refmod-selection-name">
                  {refMod?.name || entry.id}
                  {missing ? <span className="inline-warning"> — no longer saved; remove it</span> : null}
                </span>
                <label className="refmod-strength">
                  Strength
                  <input
                    aria-label={`Strength for ${refMod?.name || entry.id}`}
                    max="1"
                    min="0"
                    onChange={(event) => setStrength(entry.id, Number(event.target.value))}
                    step="0.05"
                    type="range"
                    value={entry.strength}
                  />
                  <output>{Number(entry.strength).toFixed(2)}</output>
                </label>
                <button className="secondary-action" onClick={() => remove(entry.id)} type="button">
                  Remove
                </button>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted">
          No RefMods selected.{" "}
          {status === "ready" && !refMods.length ? (
            <button className="link-button" onClick={() => setActiveView?.("Train")} type="button">
              Create one in Training Studio → RefMod
            </button>
          ) : null}
        </p>
      )}
      <p className="muted">
        A RefMod is a saved reference built from your images; it can be the only reference. Strength 0
        removes its contribution.
      </p>
    </div>
  );
}
