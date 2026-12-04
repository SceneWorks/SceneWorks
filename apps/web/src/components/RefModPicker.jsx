import React, { useMemo, useRef, useState } from "react";
import { useAppContext } from "../context/AppContext.js";
import { refModsApi } from "../api/refModsResources.js";
import { errorMessage } from "../errorMessage.js";
import { refModAvailability, refModChangedSincePin, refModDisplayName, refModImportForm } from "../refMods.js";
import { refModFrameCount, slotLabel } from "../imageRefModSlots.js";
import { DEFAULT_REF_MOD_STRENGTH } from "../videoModelLimits.js";
import { RefModLibrary } from "./RefModLibrary.jsx";
import { InfoTip } from "./InfoTip.jsx";
import { RefModGuideLink } from "./RefModGuide.jsx";

// Saved MiniMax-H3 RefMod picker for Video Studio (SW-6056) and Image Studio (SW-7367). Deliberately separate from the LoRA
// picker: a RefMod is reference conditioning from its own catalog (GET /api/v1/ref-mods), applied as
// `refModIds: [{ id, strength }]`. Rendered only where the model declares `limits.maxRefMods`.
//
// SW-6058: only an installed RefMod can be added. A selected RefMod whose file was removed, moved or
// changed since it was saved is badged with the server's reason and offers Relink… (choose its file)
// or Remove; the API and worker refuse it until then. "Manage RefMods" opens the shared library
// (import, inspect, export, rename, delete, relink).
//
// `catalog` is the studio's one `useRefModCatalog` instance (the global library plus the active
// project's), shared with the composition panel so both always read the same list.
//
// SW-7369: a selection restored from a saved request is pinned to that request's file. The row says so,
// warns when the RefMod has another file now, and only the user can drop the pin.
//
// `slotCounts` (Image Studio) maps a selected id to the reference slots it takes, shown on its row;
// `children` render under the selection.
export function RefModPicker({
  selections,
  onChange,
  cap,
  catalog,
  guideSection = "using-refmods-in-video-studio",
  slotCounts = null,
  children = null,
}) {
  const { token, activeProject, openRefModCreation } = useAppContext();
  const projectId = activeProject?.id ?? "";
  const { refMods, status, error, reload } = catalog;
  const [managing, setManaging] = useState(false);
  const [relinkError, setRelinkError] = useState("");
  const relinkInput = useRef(null);
  const relinkTarget = useRef(null);
  const byId = useMemo(() => new Map(refMods.map((refMod) => [refMod.id, refMod])), [refMods]);
  const selectedIds = new Set(selections.map((entry) => entry.id));
  const available = refMods.filter(
    (refMod) => refModAvailability(refMod).usable && !selectedIds.has(refMod.id),
  );
  const atCap = selections.length >= cap;

  function add(id) {
    // The library can add past the cap, as a handoff can: the studio then says how many to remove.
    if (!id || selectedIds.has(id)) return;
    onChange([...selections, { id, strength: DEFAULT_REF_MOD_STRENGTH }]);
  }
  function setStrength(id, strength) {
    onChange(selections.map((entry) => (entry.id === id ? { ...entry, strength } : entry)));
  }
  function unpin(id) {
    onChange(selections.map((entry) => (entry.id === id ? { ...entry, artifactSha256: undefined } : entry)));
  }
  function remove(id) {
    onChange(selections.filter((entry) => entry.id !== id));
  }
  function startRelink(id) {
    relinkTarget.current = id;
    relinkInput.current?.click();
  }
  async function relink(event) {
    const files = [...(event.target.files ?? [])];
    event.target.value = "";
    const id = relinkTarget.current;
    if (!id || !files.length) return;
    const { form, accepted, refused } = refModImportForm(files);
    if (accepted !== 1) {
      setRelinkError(refused[0]?.error ?? "Choose exactly one .safetensors file to relink.");
      return;
    }
    try {
      await refModsApi.relink(id, form, token, byId.get(id)?.projectId);
      setRelinkError("");
      reload();
    } catch (err) {
      setRelinkError(errorMessage(err, "Couldn't relink the RefMod."));
    }
  }

  return (
    <div className="refmod-picker" aria-label="RefMods">
      <div className="asset-picker-head">
        <span className="asset-picker-label">
          RefMods <RefModGuideLink section={guideSection} />
        </span>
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
              {refMod.scope === "project" ? " · This project" : ""}
              {slotCounts
                ? refModFrameCount(refMod) === null
                  ? ""
                  : ` (${slotLabel(refModFrameCount(refMod))})`
                : Number.isFinite(refMod.tokenCount)
                  ? ` (${refMod.tokenCount.toLocaleString()} tokens)`
                  : ""}
            </option>
          ))}
        </select>
        <button className="link-button" onClick={() => setManaging((open) => !open)} type="button">
          {managing ? "Close RefMod library" : "Manage RefMods"}
        </button>
      </div>
      {status === "error" ? <p className="inline-warning">{error}</p> : null}
      {relinkError ? <p className="inline-warning">{relinkError}</p> : null}
      <input accept=".safetensors,.json" aria-label="Relink selected RefMod file" hidden multiple onChange={relink} ref={relinkInput} type="file" />
      {selections.length ? (
        <ul className="refmod-selection-list">
          {selections.map((entry) => {
            const refMod = byId.get(entry.id);
            const availability = refModAvailability(refMod);
            const gone = status === "ready" && !refMod;
            const name = refModDisplayName(refMod, entry);
            const changed = refModChangedSincePin(refMod, entry);
            const unusable = status === "ready" && refMod && !availability.usable;
            return (
              <li key={entry.id} className="refmod-selection" data-install-state={refMod?.installState ?? "deleted"}>
                <span className="refmod-selection-name">
                  {name}
                  {refMod?.scope === "project" ? <span className="refmod-badge">This project</span> : null}
                  {slotCounts && refMod && slotCounts.get(entry.id) != null ? (
                    <span className="refmod-badge">{slotLabel(slotCounts.get(entry.id))}</span>
                  ) : null}
                  {gone ? <span className="inline-warning"> — no longer saved; remove it</span> : null}
                  {unusable ? (
                    <>
                      {" "}
                      <span className="refmod-badge warning">{availability.label}</span>
                      <span className="inline-warning refmod-selection-message"> {availability.message}</span>
                    </>
                  ) : null}
                </span>
                <label className="refmod-strength">
                  Strength
                  <InfoTip label="About Strength">
                    Blends the RefMod toward a blurred copy of itself; 1 uses it as saved. 0 adds no tokens — keep it
                    selected for an A/B comparison.
                  </InfoTip>
                  <input
                    aria-label={`Strength for ${name}`}
                    max="1"
                    min="0"
                    onChange={(event) => setStrength(entry.id, Number(event.target.value))}
                    step="0.05"
                    type="range"
                    value={entry.strength}
                  />
                  <output>{Number(entry.strength).toFixed(2)}</output>
                </label>
                {unusable ? (
                  <button className="secondary-action" onClick={() => startRelink(entry.id)} type="button">
                    Relink…
                  </button>
                ) : null}
                <button className="secondary-action" onClick={() => remove(entry.id)} type="button">
                  Remove
                </button>
                {entry.artifactSha256 && refMod && !unusable ? (
                  <p className={changed ? "inline-warning" : "muted"}>
                    {changed
                      ? "This RefMod was re-created since this request was made; the saved request names its earlier file and will be refused. "
                      : `Pinned to file ${entry.artifactSha256.slice(0, 12)}… from the saved request. `}
                    <button className="secondary-action" onClick={() => unpin(entry.id)} type="button">
                      Use its current file
                    </button>
                  </p>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="field-hint">
          No RefMods selected.{" "}
          {status === "ready" && !refMods.length && openRefModCreation ? (
            <button className="link-button" onClick={() => openRefModCreation()} type="button">
              Create one in Training Studio → RefMod
            </button>
          ) : null}
        </p>
      )}
      {children}
      <p className="field-hint">
        A RefMod is a saved reference built from your images; it can be the only reference. Strength 0
        removes its contribution.
      </p>
      {managing ? (
        <RefModLibrary
          error={error}
          onUse={(refMod) => add(refMod.id)}
          projectId={projectId}
          refMods={refMods}
          reload={reload}
          status={status}
          token={token}
          useLabel="Add to render"
        />
      ) : null}
    </div>
  );
}
