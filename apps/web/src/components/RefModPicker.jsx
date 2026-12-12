import React, { useMemo, useRef, useState } from "react";
import { useAppContext } from "../context/AppContext.js";
import { refModsApi } from "../api/refModsResources.js";
import { errorMessage } from "../errorMessage.js";
import {
  refModAvailability,
  refModChangedSincePin,
  refModConceptLabel,
  refModDisplayName,
  refModImportForm,
  refModMatches,
} from "../refMods.js";
import { refModFrameCount, slotLabel } from "../imageRefModSlots.js";
import { DEFAULT_REF_MOD_STRENGTH } from "../videoModelLimits.js";
import { Icon } from "./Icons.jsx";
import { InfoTip } from "./InfoTip.jsx";
import { RefModComposition, RefModEntryOptions, RefModPromptHint } from "./RefModCompositionPanel.jsx";
import { RefModSlider } from "./RefModField.jsx";
import { RefModGuideLink } from "./RefModGuide.jsx";
import { RefModImport } from "./RefModImport.jsx";

const IDLE_PREVIEW = { status: "idle", preview: null, error: "" };

// Applying saved MiniMax-H3 RefMods: the RefMods settings tab of Video Studio (SW-6056) and Image Studio
// (SW-7367). Deliberately separate from the LoRA picker, whose look it shares: a RefMod is reference
// conditioning from its own catalog (GET /api/v1/ref-mods), applied as `refModIds: [{ id, strength }]`.
// Rendered only where the model declares `limits.maxRefMods`.
//
// One row per selected RefMod holds everything about it: strength, and its own composition options,
// closed. Under the rows come what the references cost, the request-level Composition, also closed,
// and the prompt hint.
//
// SW-6058: only an installed RefMod can be added. A selected RefMod whose file was removed, moved or
// changed since it was saved is badged with the server's reason and offers Relink… (choose its file)
// or Remove; the API and worker refuse it until then. New files can be imported where one is added;
// everything else about a saved RefMod is on the Models page, which "Manage RefMods" opens.
//
// `catalog` is the studio's one `useRefModCatalog` instance (the global library plus the active
// project's).
//
// SW-7369: a selection restored from a saved request is pinned to that request's file. The row says so,
// warns when the RefMod has another file now, and only the user can drop the pin.
//
// `imageReferences` (Image Studio) is how many native reference images the request carries. An image
// counts reference slots: `slotCounts` maps a selected id to those it takes, and `children` is the
// total. Video counts tokens and passes neither.
export function RefModPicker({
  selections,
  onChange,
  cap,
  catalog,
  guideSection = "using-refmods-in-video-studio",
  composition = null,
  onCompositionChange,
  preview = IDLE_PREVIEW,
  onApplyPromptHint,
  notice = "",
  imageReferences,
  slotCounts = null,
  children = null,
}) {
  const image = imageReferences !== undefined;
  const resolved = preview.preview;
  const { token, activeProject, openRefModCreation, openRefModLibrary } = useAppContext();
  const projectId = activeProject?.id ?? "";
  const { refMods, status, error, reload } = catalog;
  const [adding, setAdding] = useState(false);
  const [query, setQuery] = useState("");
  const [relinkError, setRelinkError] = useState("");
  const relinkInput = useRef(null);
  const relinkTarget = useRef(null);
  const byId = useMemo(() => new Map(refMods.map((refMod) => [refMod.id, refMod])), [refMods]);
  const selectedIds = new Set(selections.map((entry) => entry.id));
  const available = refMods.filter(
    (refMod) => refModAvailability(refMod).usable && !selectedIds.has(refMod.id),
  );
  const atCap = selections.length >= cap;
  const matches = available.filter((refMod) => refModMatches(refMod, query));

  // What a RefMod costs here: reference slots on a still, tokens in a clip.
  function cost(refMod, slots = refModFrameCount(refMod)) {
    if (image) return slots === null || slots === undefined ? "" : slotLabel(slots);
    return Number.isFinite(refMod?.tokenCount) ? `${refMod.tokenCount.toLocaleString()} tokens` : "";
  }
  function catalogMeta(refMod) {
    return [refModConceptLabel(refMod), refMod.scope === "project" ? "This project" : "", cost(refMod)].filter(Boolean).join(" · ");
  }
  // A card says what the engine packs of it, once it has answered.
  function entryMeta(entry, index, refMod) {
    let packed = cost(refMod, slotCounts?.get(entry.id));
    if (Array.isArray(resolved?.blocks)) {
      const blocks = resolved.blocks.filter((block) => block.entry === index).length;
      if (!resolved.activeEntries?.includes(index)) packed = `${image ? `${packed}, ` : ""}not packed (zero strength, or off its axis side)`;
      else if (!image && blocks > 1) packed = `${packed} × ${blocks} copies`;
    }
    return [refModConceptLabel(refMod), packed].filter(Boolean).join(" · ");
  }
  function pick(id) {
    onChange([...selections, { id, strength: DEFAULT_REF_MOD_STRENGTH }]);
    setAdding(false);
    setQuery("");
  }
  function setOptions(index, options) {
    onChange(
      selections.map((entry, at) => {
        if (at !== index) return entry;
        const { options: _previous, ...rest } = entry;
        return options ? { ...rest, options } : rest;
      }),
    );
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
    <section className="refmod-picker" aria-label="RefMods">
      <header className="refmod-picker-head">
        <span className="settings-bar-label">
          RefMods
          <InfoTip help="refmods-guide#refmods-and-loras" label="About RefMods">
            A RefMod is a saved reference built from your images or clips. It can be the only reference.
          </InfoTip>
        </span>
        <RefModGuideLink section={guideSection} />
        {openRefModLibrary ? (
          <button className="refmod-text-button" onClick={() => openRefModLibrary()} type="button">
            Manage RefMods
          </button>
        ) : null}
      </header>
      {notice ? <p className="inline-warning refmod-preset-notice">{notice}</p> : null}
      {status === "error" ? <p className="inline-warning">{error}</p> : null}
      {relinkError ? <p className="inline-warning">{relinkError}</p> : null}
      <input accept=".safetensors,.json" aria-label="Relink selected RefMod file" hidden multiple onChange={relink} ref={relinkInput} type="file" />
      {selections.length ? (
        <ul className="refmod-selection-list">
          {selections.map((entry, index) => {
            const refMod = byId.get(entry.id);
            const availability = refModAvailability(refMod);
            const gone = status === "ready" && !refMod;
            const name = refModDisplayName(refMod, entry);
            const changed = refModChangedSincePin(refMod, entry);
            const unusable = status === "ready" && refMod && !availability.usable;
            return (
              <li key={entry.id} className="refmod-selection" data-install-state={refMod?.installState ?? "deleted"}>
                <div className="refmod-catalog-summary">
                  <span className="refmod-name">
                    <strong>{name}</strong>
                    {refMod?.scope === "project" ? <span className="refmod-badge">This project</span> : null}
                    {unusable ? <span className="refmod-badge warning">{availability.label}</span> : null}
                  </span>
                  <span className="refmod-meta">{entryMeta(entry, index, refMod)}</span>
                </div>
                <div className="refmod-strength">
                  <span className="field-label">
                    Strength
                    <InfoTip help="refmods-guide#strength" label="About Strength">
                      Blends the RefMod toward a blurred copy of itself; 1 uses it as saved. 0 adds no tokens — keep it
                      selected for an A/B comparison.
                    </InfoTip>
                  </span>
                  <RefModSlider label={`Strength for ${name}`} onChange={(value) => setStrength(entry.id, value)} value={entry.strength} />
                </div>
                <RefModEntryOptions
                  axes={composition?.axes ?? []}
                  entry={entry}
                  image={image}
                  index={index}
                  onOptions={(options) => setOptions(index, options)}
                  preview={resolved}
                  refMod={refMod}
                />
                <button aria-label={`Remove ${name}`} className="icon-btn" onClick={() => remove(entry.id)} title="Remove" type="button">
                  <Icon.Close size={16} />
                </button>
                {gone ? <p className="refmod-problem">This RefMod is no longer saved. Remove it.</p> : null}
                {unusable ? (
                  <p className="refmod-problem">
                    {availability.message}{" "}
                    <button className="refmod-text-button" onClick={() => startRelink(entry.id)} type="button">
                      Relink…
                    </button>
                  </p>
                ) : null}
                {entry.artifactSha256 && refMod && !unusable ? (
                  <p className={changed ? "refmod-problem" : "refmod-note"}>
                    {changed
                      ? "This RefMod was re-created since this request was made; the saved request names its earlier file and will be refused. "
                      : `Pinned to file ${entry.artifactSha256.slice(0, 12)}… from the saved request. `}
                    <button className="refmod-text-button" onClick={() => unpin(entry.id)} type="button">
                      Use its current file
                    </button>
                  </p>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : null}

      <button
        aria-expanded={adding}
        className="lora-add"
        data-count={atCap ? "" : `· ${available.length} available`}
        disabled={atCap || status !== "ready"}
        onClick={() => setAdding((open) => !open)}
        type="button"
      >
        <Icon.Plus size={15} />
        <span>{atCap ? `Up to ${cap} RefMods` : "Add RefMod"}</span>
      </button>
      {adding && !atCap ? (
        <div className="lora-picker-panel">
          {available.length ? (
            <div className="lora-search-list">
              <input
                aria-label="Search saved RefMods"
                autoFocus
                className="lora-search-input"
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search RefMods…"
                type="search"
                value={query}
              />
              {matches.length ? (
                <div className="lora-picker-list">
                  {matches.map((refMod) => (
                    <button className="lora-pick-row" key={refMod.id} onClick={() => pick(refMod.id)} type="button">
                      <span className="lora-slot-meta">
                        <strong>{refMod.name || refMod.id}</strong>
                        <small>{catalogMeta(refMod)}</small>
                      </span>
                      <span className="lora-pick-add">Add</span>
                    </button>
                  ))}
                </div>
              ) : (
                <p className="lora-pick-empty" role="status">No RefMods match your search.</p>
              )}
            </div>
          ) : (
            <p className="lora-pick-empty">
              {refMods.length ? "Every usable RefMod is already added." : "No RefMods saved yet. "}
              {!refMods.length && openRefModCreation ? (
                <button className="refmod-text-button" onClick={() => openRefModCreation()} type="button">
                  Create one in Training Studio
                </button>
              ) : null}
            </p>
          )}
          <RefModImport projectId={projectId} reload={reload} token={token} />
        </div>
      ) : null}

      <div className="refmod-picker-foot">
        {children}
        {image ? null : <TokenTotal preview={preview} />}
        <RefModComposition
          composition={composition}
          imageReferences={imageReferences}
          onCompositionChange={onCompositionChange}
          onSelectionsChange={onChange}
          preview={preview}
          selections={selections}
        />
      </div>
      <RefModPromptHint hint={resolved?.promptHint} onApply={onApplyPromptHint} />
    </section>
  );
}

// Video: the engine's count of what the references cost, or why it has none. An image counts reference
// slots instead, which Image Studio passes as `children`.
function TokenTotal({ preview }) {
  const resolved = preview.preview;
  const native = resolved?.nativeConditionTokens;
  return (
    <div aria-live="polite" className="refmod-totals">
      {preview.status === "error" ? <p className="inline-warning">{preview.error}</p> : null}
      {preview.status === "unavailable" ? <p className="refmod-note">{preview.error}</p> : null}
      {Array.isArray(resolved?.blocks) ? (
        <p>
          <strong>{Number(resolved.totalTokens).toLocaleString()} reference tokens</strong>
          <InfoTip help="refmods-guide#tokens-capacity-and-refusals" label="About reference tokens">
            RefMod tokens after axes, copies, scramble and zero strengths, plus keyframes, guide clip and native references. This
            is what admission charges. RefMod tokens above 429,408 (copies included) are refused.
          </InfoTip>
          <span className="refmod-meta">
            RefMods {Number(resolved.refModTokens).toLocaleString()} ({resolved.blocks.length} block
            {resolved.blocks.length === 1 ? "" : "s"}, copies included)
            {native === null || native === undefined
              ? " · keyframes, guide clip and reference media are counted once their size is known"
              : native
                ? ` · keyframes, guide clip and reference media ${Number(native).toLocaleString()}`
                : ""}
            {resolved.scrambled ? " · scrambled" : ""}
          </span>
        </p>
      ) : preview.status === "loading" ? (
        <p className="refmod-note">Resolving the composition…</p>
      ) : null}
    </div>
  );
}
