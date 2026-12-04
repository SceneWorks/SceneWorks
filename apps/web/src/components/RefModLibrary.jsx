import React, { useRef, useState } from "react";
import { refModsApi } from "../api/refModsResources.js";
import { appConfirm } from "../appConfirm.jsx";
import { errorMessage } from "../errorMessage.js";
import { saveExportFile } from "../saveExportFile.js";
import {
  describeRefModMode,
  describeRefModResult,
  refModAvailability,
  refModConceptLabel,
  refModExportFileName,
  refModImportForm,
} from "../refMods.js";
import { OverflowMenu } from "./OverflowMenu.jsx";
import "./RefMods.css";

// The saved MiniMax-H3 RefMods (SW-6058) on the Models page: inspect every metadata field; export an
// upstream-loadable file (with or without SceneWorks provenance) or its legacy sidecar; rename, delete,
// and relink an entry whose file was removed, moved or changed. A missing or stale RefMod is badged and
// cannot be used until it is relinked. `RefModImport` adds new files.
//
// A row shows what the RefMod is and how to use it; everything else is in its More menu. `refMods` are
// the ones to list, and `emptyLabel` says why there are none.
export function RefModLibrary({ token, refMods, status, error, reload, onUse, onUseInImage, onReuseRecipe, emptyLabel }) {
  const [notice, setNotice] = useState("");
  const [problems, setProblems] = useState([]);
  const [busy, setBusy] = useState(new Set());
  const [renaming, setRenaming] = useState(null); // { id, value }
  const [inspected, setInspected] = useState({}); // id → { status, data, error }
  const relinkInput = useRef(null);
  const relinkTarget = useRef(null);

  async function withBusy(id, work) {
    setBusy((current) => new Set(current).add(id));
    try {
      await work();
    } finally {
      setBusy((current) => {
        const next = new Set(current);
        next.delete(id);
        return next;
      });
    }
  }

  async function exportFile(refMod, options = {}) {
    await withBusy(refMod.id, async () => {
      try {
        const blob = await refModsApi.exportFile(refMod.id, { ...options, projectId: refMod.projectId }, token);
        const name = refModExportFileName(refMod, options);
        await saveExportFile(
          new File([blob], name, { type: options.sidecar ? "application/json" : "application/octet-stream" }),
        );
      } catch (err) {
        setProblems([errorMessage(err, `Couldn't export “${refMod.name || refMod.id}”.`)]);
      }
    });
  }

  async function saveRename() {
    const { id, value } = renaming ?? {};
    if (!id || !value.trim()) return;
    await withBusy(id, async () => {
      try {
        const refMod = refMods.find((entry) => entry.id === id);
        await refModsApi.rename(id, value.trim(), token, refMod?.projectId);
        setRenaming(null);
        reload?.();
      } catch (err) {
        setProblems([errorMessage(err, "Couldn't rename the RefMod.")]);
      }
    });
  }

  async function remove(refMod) {
    const proceed = await appConfirm({
      title: "Delete RefMod?",
      message: `Delete RefMod “${refMod.name || refMod.id}”? Its saved file is removed.`,
      confirmLabel: "Delete",
      tone: "danger",
    });
    if (!proceed) return;
    await withBusy(refMod.id, async () => {
      try {
        await refModsApi.item(refMod.id, token, { method: "DELETE" }, refMod.projectId);
        reload?.();
      } catch (err) {
        setProblems([errorMessage(err, "Couldn't delete the RefMod.")]);
      }
    });
  }

  function startRelink(refMod) {
    relinkTarget.current = refMod;
    relinkInput.current?.click();
  }

  async function relink(event) {
    const files = [...(event.target.files ?? [])];
    event.target.value = "";
    const refMod = relinkTarget.current;
    if (!refMod || !files.length) return;
    const { form, accepted, refused } = refModImportForm(files);
    if (accepted !== 1) {
      setNotice("");
      setProblems(
        accepted
          ? [`${refMod.name}: Choose exactly one .safetensors file to relink.`]
          : refused.map((item) => `${item.fileName}: ${item.error}`),
      );
      return;
    }
    await withBusy(refMod.id, async () => {
      try {
        await refModsApi.relink(refMod.id, form, token, refMod.projectId);
        setNotice(`Relinked “${refMod.name || refMod.id}”.`);
        setProblems([]);
        reload?.();
      } catch (err) {
        setProblems([errorMessage(err, "Couldn't relink the RefMod.")]);
      }
    });
  }

  async function toggleInspect(refMod) {
    if (inspected[refMod.id]) {
      setInspected((current) => {
        const next = { ...current };
        delete next[refMod.id];
        return next;
      });
      return;
    }
    setInspected((current) => ({ ...current, [refMod.id]: { status: "loading" } }));
    try {
      const data = await refModsApi.inspect(refMod.id, token, {}, refMod.projectId);
      setInspected((current) => ({ ...current, [refMod.id]: { status: "ready", data } }));
    } catch (err) {
      setInspected((current) => ({
        ...current,
        [refMod.id]: { status: "error", error: errorMessage(err, "Couldn't read the RefMod's metadata.") },
      }));
    }
  }

  return (
    <div className="refmod-library">
      {notice ? <p className="refmod-note" role="status">{notice}</p> : null}
      {problems.length ? (
        <ul className="refmod-import-problems" aria-label="RefMod problems">
          {problems.map((problem) => (
            <li className="inline-warning" key={problem}>{problem}</li>
          ))}
        </ul>
      ) : null}
      <input accept=".safetensors,.json" aria-label="Relink RefMod file" hidden multiple onChange={relink} ref={relinkInput} type="file" />

      {status === "error" ? <p className="inline-warning">{error}</p> : null}
      {status === "loading" ? <p className="refmod-note">Loading saved RefMods…</p> : null}
      {status === "ready" && !refMods.length ? (
        <p className="models-empty">{emptyLabel}</p>
      ) : null}
      {refMods.length ? (
        <ul className="refmod-catalog" aria-label="Saved RefMods">
          {refMods.map((refMod) => {
            const availability = refModAvailability(refMod);
            const working = busy.has(refMod.id);
            const inspection = inspected[refMod.id];
            const name = refMod.name || refMod.id;
            return (
              <li key={refMod.id} className="refmod-catalog-item" data-install-state={refMod.installState}>
                <div className="refmod-catalog-summary">
                  {renaming?.id === refMod.id ? (
                    <span className="refmod-rename">
                      <input
                        aria-label={`New name for ${name}`}
                        autoFocus
                        onChange={(event) => setRenaming({ id: refMod.id, value: event.target.value })}
                        onKeyDown={(event) => {
                          if (event.key === "Enter") saveRename();
                          if (event.key === "Escape") {
                            event.stopPropagation();
                            setRenaming(null);
                          }
                        }}
                        type="text"
                        value={renaming.value}
                      />
                      <button className="secondary-action" disabled={working || !renaming.value.trim()} onClick={saveRename} type="button">
                        Save name
                      </button>
                      <button className="secondary-action" onClick={() => setRenaming(null)} type="button">
                        Cancel
                      </button>
                    </span>
                  ) : (
                    <span className="refmod-name">
                      <strong>{name}</strong>
                      {availability.usable ? null : <span className="refmod-badge warning">{availability.label}</span>}
                      {refMod.origin === "import" ? <span className="refmod-badge">Imported</span> : null}
                      {refMod.scope === "project" ? <span className="refmod-badge">This project</span> : null}
                    </span>
                  )}
                  {refMod.description ? <span className="refmod-description">{refMod.description}</span> : null}
                  <span className="refmod-meta">
                    {[refModConceptLabel(refMod), describeRefModMode(refMod), describeRefModResult(refMod)]
                      .filter(Boolean)
                      .join(" · ")}
                  </span>
                  {availability.usable ? null : <span className="refmod-problem">{availability.message}</span>}
                </div>
                <div className="refmod-catalog-actions">
                  {availability.usable ? (
                    <>
                      {onUse ? (
                        <button className="secondary-action" onClick={() => onUse(refMod)} type="button">
                          Use in Video Studio
                        </button>
                      ) : null}
                      {onUseInImage ? (
                        <button className="secondary-action" onClick={() => onUseInImage(refMod)} type="button">
                          Use in Image Studio
                        </button>
                      ) : null}
                    </>
                  ) : (
                    <button className="secondary-action" disabled={working} onClick={() => startRelink(refMod)} type="button">
                      Relink…
                    </button>
                  )}
                  <OverflowMenu
                    disabled={working}
                    items={[
                      { label: inspection ? "Hide details" : "Details", onSelect: () => toggleInspect(refMod) },
                      onReuseRecipe && { label: "Reuse recipe", disabled: !refMod.recipe, onSelect: () => onReuseRecipe(refMod) },
                      { label: "Rename", onSelect: () => setRenaming({ id: refMod.id, value: refMod.name ?? "" }) },
                      { label: "Export", disabled: !availability.usable, onSelect: () => exportFile(refMod) },
                      {
                        label: "Export without provenance",
                        disabled: !availability.usable,
                        onSelect: () => exportFile(refMod, { stripProvenance: true }),
                      },
                      {
                        label: "Export .json sidecar",
                        disabled: !availability.usable,
                        onSelect: () => exportFile(refMod, { sidecar: true }),
                      },
                      { label: "Delete", danger: true, onSelect: () => remove(refMod) },
                    ]}
                    label={working ? "Working…" : "More"}
                    name={`More actions for ${name}`}
                  />
                </div>
                {inspection ? <RefModInspector inspection={inspection} /> : null}
              </li>
            );
          })}
        </ul>
      ) : null}
    </div>
  );
}

function Field({ label, children }) {
  if (children === undefined || children === null || children === "") return null;
  return (
    <>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </>
  );
}

// Every field the stored file declares (GET /api/v1/ref-mods/:id/inspect).
function RefModInspector({ inspection }) {
  if (inspection.status === "loading") return <p className="refmod-note">Reading metadata…</p>;
  if (inspection.status === "error") return <p className="inline-warning">{inspection.error}</p>;
  const meta = inspection.data?.metadata;
  if (!meta) {
    return <p className="inline-warning">The file is not available, so only the catalog entry is shown. Relink it to inspect it.</p>;
  }
  const provenance = meta.provenance ?? null;
  return (
    <dl className="refmod-inspector" aria-label={`Metadata of ${meta.name}`}>
      <Field label="Name in file">{meta.name}</Field>
      <Field label="Concept">
        {meta.conceptType}
        {meta.conceptDescription ? ` — ${meta.conceptDescription}` : ""}
      </Field>
      <Field label="Description">{meta.description}</Field>
      <Field label="Prompt hint">{meta.promptHint ? <code>{meta.promptHint}</code> : "none (no description)"}</Field>
      <Field label="Mode">{meta.modeAlias ? `${meta.mode} (written as “${meta.modeAlias}”)` : meta.mode}</Field>
      <Field label="Kind">{meta.kind}</Field>
      <Field label="Latent">{`${meta.latentShape.join(" × ")} ${meta.dtype}`}</Field>
      <Field label="Tokens">{Number(meta.tokenCount).toLocaleString()}</Field>
      <Field label="Tags">{meta.tags?.length ? meta.tags.join(", ") : null}</Field>
      <Field label="Source">{[meta.source, meta.sourceShape].filter(Boolean).join(" · ")}</Field>
      <Field label="Pool">{meta.pool}</Field>
      <Field label="Refinement steps">{meta.optimizeSteps ? String(meta.optimizeSteps) : null}</Field>
      <Field label="Format version">{meta.formatVersion != null ? String(meta.formatVersion) : null}</Field>
      <Field label="Other keys">{meta.extraKeys?.length ? meta.extraKeys.join(", ") : null}</Field>
      <Field label="Recipe">{meta.recipe ? <code>{JSON.stringify(meta.recipe)}</code> : null}</Field>
      <Field label="Imported from">
        {meta.imports?.length
          ? meta.imports
              .map((record) => `${record.sourceFileName} (sha256 ${String(record.sourceSha256 ?? "").slice(0, 12)}…, ${record.importedAt})`)
              .join("; ")
          : null}
      </Field>
      <Field label="Provenance">
        {provenance ? (
          <details>
            <summary>SceneWorks provenance</summary>
            <pre>{JSON.stringify(provenance, null, 2)}</pre>
          </details>
        ) : null}
      </Field>
    </dl>
  );
}
