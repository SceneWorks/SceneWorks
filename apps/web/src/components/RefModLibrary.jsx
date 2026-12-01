import React, { useRef, useState } from "react";
import { refModsApi } from "../api/refModsResources.js";
import { errorMessage } from "../errorMessage.js";
import { saveExportFile } from "../saveExportFile.js";
import {
  describeRefModMode,
  describeRefModResult,
  refModAvailability,
  refModExportFileName,
  refModImportForm,
} from "../refMods.js";

// The saved MiniMax-H3 RefMod library (SW-6058), shared by Training Studio → RefMod and the Video
// Studio RefMod picker: import portable files (upstream / community `.safetensors`, with legacy
// `.json` sidecars) by upload or from a folder on the SceneWorks host, inspect every metadata field,
// export an upstream-loadable file (with or without SceneWorks provenance) or its legacy sidecar,
// rename, delete, and relink an entry whose file was removed, moved or changed. A missing or stale
// RefMod is badged and cannot be used until it is relinked.
export function RefModLibrary({ token, refMods, status, error, reload, onUse, useLabel = "Use in Video Studio", onReuseRecipe }) {
  const [importing, setImporting] = useState(false);
  const [notice, setNotice] = useState("");
  const [problems, setProblems] = useState([]);
  const [sourcePath, setSourcePath] = useState("");
  const [busy, setBusy] = useState(new Set());
  const [renaming, setRenaming] = useState(null); // { id, value }
  const [inspected, setInspected] = useState({}); // id → { status, data, error }
  const relinkInput = useRef(null);
  const relinkTarget = useRef(null);

  function report({ imported = [], rejected = [] }, local = []) {
    const names = imported.map((entry) => `“${entry.name}”`).join(", ");
    setNotice(imported.length ? `Imported ${imported.length} RefMod${imported.length === 1 ? "" : "s"}: ${names}.` : "");
    setProblems([...local, ...rejected].map((item) => `${item.fileName}: ${item.error}`));
  }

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

  async function importFiles(event) {
    const files = [...(event.target.files ?? [])];
    event.target.value = "";
    if (!files.length) return;
    const { form, accepted, refused } = refModImportForm(files);
    if (!accepted) {
      report({}, refused);
      return;
    }
    setImporting(true);
    try {
      report(await refModsApi.importFiles(form, token), refused);
      reload?.();
    } catch (err) {
      report({ rejected: err.context?.rejected ?? [] }, refused);
      if (!err.context?.rejected?.length) setProblems((current) => [...current, errorMessage(err, "Couldn't import the RefMods.")]);
    } finally {
      setImporting(false);
    }
  }

  async function importPath() {
    const path = sourcePath.trim();
    if (!path) return;
    setImporting(true);
    try {
      report(await refModsApi.importFiles({ sources: [{ path }] }, token));
      setSourcePath("");
      reload?.();
    } catch (err) {
      report({ rejected: err.context?.rejected ?? [] });
      if (!err.context?.rejected?.length) setProblems([errorMessage(err, "Couldn't import from that path.")]);
    } finally {
      setImporting(false);
    }
  }

  async function exportFile(refMod, options = {}) {
    await withBusy(refMod.id, async () => {
      try {
        const blob = await refModsApi.exportFile(refMod.id, options, token);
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
        await refModsApi.rename(id, value.trim(), token);
        setRenaming(null);
        reload?.();
      } catch (err) {
        setProblems([errorMessage(err, "Couldn't rename the RefMod.")]);
      }
    });
  }

  async function remove(refMod) {
    if (!window.confirm(`Delete RefMod “${refMod.name || refMod.id}”? Its saved file is removed.`)) return;
    await withBusy(refMod.id, async () => {
      try {
        await refModsApi.item(refMod.id, token, { method: "DELETE" });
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
      report({}, accepted ? [{ fileName: refMod.name, error: "Choose exactly one .safetensors file to relink." }] : refused);
      return;
    }
    await withBusy(refMod.id, async () => {
      try {
        await refModsApi.relink(refMod.id, form, token);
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
      const data = await refModsApi.inspect(refMod.id, token);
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
      <div className="refmod-import" aria-label="Import RefMods">
        <label className="secondary-action file-picker-row">
          {importing ? "Importing…" : "Import RefMod files…"}
          <input
            accept=".safetensors,.json"
            aria-label="Import RefMod files"
            disabled={importing}
            hidden
            multiple
            onChange={importFiles}
            type="file"
          />
        </label>
        <span className="refmod-import-path">
          <input
            aria-label="Import RefMods from a path"
            disabled={importing}
            onChange={(event) => setSourcePath(event.target.value)}
            placeholder="Path to a .safetensors file or folder on the SceneWorks host"
            type="text"
            value={sourcePath}
          />
          <button className="secondary-action" disabled={importing || !sourcePath.trim()} onClick={importPath} type="button">
            Import from path
          </button>
        </span>
        <p className="training-field-hint">
          Portable RefMods (upstream ComfyUI-MiniMaxH3Mod or community .safetensors files, with an optional legacy
          .json sidecar) are checked before anything is saved and copied in — the original file is never moved or
          changed. Paths must be inside the RefMod data folder or a configured models folder.
        </p>
        {notice ? <p className="muted" role="status">{notice}</p> : null}
        {problems.length ? (
          <ul className="refmod-import-problems" aria-label="RefMod problems">
            {problems.map((problem) => (
              <li className="inline-warning" key={problem}>{problem}</li>
            ))}
          </ul>
        ) : null}
      </div>
      <input accept=".safetensors,.json" aria-label="Relink RefMod file" hidden multiple onChange={relink} ref={relinkInput} type="file" />

      {status === "error" ? <p className="inline-warning">{error}</p> : null}
      {status === "loading" ? <p className="muted">Loading saved RefMods…</p> : null}
      {status === "ready" && !refMods.length ? <p className="muted">No RefMods yet.</p> : null}
      {refMods.length ? (
        <ul className="refmod-catalog" aria-label="Saved RefMods">
          {refMods.map((refMod) => {
            const availability = refModAvailability(refMod);
            const working = busy.has(refMod.id);
            const inspection = inspected[refMod.id];
            return (
              <li key={refMod.id} className="refmod-catalog-item" data-install-state={refMod.installState}>
                <div className="refmod-catalog-summary">
                  {renaming?.id === refMod.id ? (
                    <span className="refmod-rename">
                      <input
                        aria-label={`New name for ${refMod.name || refMod.id}`}
                        onChange={(event) => setRenaming({ id: refMod.id, value: event.target.value })}
                        onKeyDown={(event) => {
                          if (event.key === "Enter") saveRename();
                          if (event.key === "Escape") setRenaming(null);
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
                    <strong>{refMod.name || refMod.id}</strong>
                  )}
                  {availability.usable ? null : <span className="refmod-badge warning">{availability.label}</span>}
                  {refMod.origin === "import" ? <span className="refmod-badge">Imported</span> : null}
                  <span className="muted">
                    {" "}
                    {[refMod.conceptType, describeRefModMode(refMod), refMod.kind, describeRefModResult(refMod)]
                      .filter(Boolean)
                      .join(" · ")}
                  </span>
                  {refMod.description ? <p className="training-field-hint">{refMod.description}</p> : null}
                  {refMod.promptHint ? (
                    <p className="training-field-hint">
                      Prompt hint: <code>{refMod.promptHint}</code>
                    </p>
                  ) : null}
                  {availability.usable ? null : (
                    <p className="inline-warning">
                      {refMod.installState === "stale" ? "The saved file changed on disk." : "The saved file is missing."}{" "}
                      {availability.message}
                    </p>
                  )}
                </div>
                <div className="training-run-actions">
                  <button className="secondary-action" onClick={() => toggleInspect(refMod)} type="button">
                    {inspection ? "Hide details" : "Details"}
                  </button>
                  {onReuseRecipe ? (
                    <button className="secondary-action" disabled={!refMod.recipe} onClick={() => onReuseRecipe(refMod)} type="button">
                      Reuse recipe
                    </button>
                  ) : null}
                  {onUse ? (
                    <button className="primary-action" disabled={!availability.usable} onClick={() => onUse(refMod)} type="button">
                      {useLabel}
                    </button>
                  ) : null}
                  <button className="secondary-action" disabled={working || !availability.usable} onClick={() => exportFile(refMod)} type="button">
                    Export
                  </button>
                  <button
                    className="secondary-action"
                    disabled={working || !availability.usable}
                    onClick={() => exportFile(refMod, { stripProvenance: true })}
                    type="button"
                  >
                    Export without provenance
                  </button>
                  <button
                    className="secondary-action"
                    disabled={working || !availability.usable}
                    onClick={() => exportFile(refMod, { sidecar: true })}
                    type="button"
                  >
                    Export .json sidecar
                  </button>
                  <button
                    className="secondary-action"
                    disabled={working}
                    onClick={() => setRenaming({ id: refMod.id, value: refMod.name ?? "" })}
                    type="button"
                  >
                    Rename
                  </button>
                  {availability.usable ? null : (
                    <button className="secondary-action" disabled={working} onClick={() => startRelink(refMod)} type="button">
                      Relink…
                    </button>
                  )}
                  <button className="secondary-action danger" disabled={working} onClick={() => remove(refMod)} type="button">
                    {working ? "Working…" : "Delete"}
                  </button>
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
  if (inspection.status === "loading") return <p className="muted">Reading metadata…</p>;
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
