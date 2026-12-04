import React, { useEffect, useMemo, useRef, useState } from "react";
import { refModsApi } from "../api/refModsResources.js";
import { useAppContextOptional } from "../context/AppContext.js";
import { errorMessage } from "../errorMessage.js";
import { LICENSE_ACK_ERROR_CODE, licenseAcknowledgmentBlocked } from "../licenseAcknowledgment.js";
import { saveExportFile } from "../saveExportFile.js";
import {
  describeRefModMode,
  describeRefModResult,
  licenseGateModelFor,
  licenseRefusalModel,
  refModAvailability,
  refModExportFileName,
  refModImportForm,
  remoteImportBody,
  remoteImportError,
  remoteImportRepoKey,
} from "../refMods.js";
import { LicenseGateNotice, gatedRepoUrl } from "./LicenseGateNotice.jsx";

// The saved MiniMax-H3 RefMod library (SW-6058), shared by Training Studio → RefMod and the Video
// Studio RefMod picker: import portable files (upstream / community `.safetensors`, with legacy
// `.json` sidecars) by upload, from a folder on the SceneWorks host, from explicit files of a Hugging
// Face repo or from a URL (those two download in a `ref_mod_import` job) into the global library or
// the active project's; inspect every metadata field; export an upstream-loadable file (with or
// without SceneWorks provenance) or its legacy sidecar; rename, delete, and relink an entry whose
// file was removed, moved or changed. A missing or stale RefMod is badged and cannot be used until
// it is relinked. `projectId` is the active project, whose library is listed with the global one.
export function RefModLibrary({
  token,
  projectId = "",
  refMods,
  status,
  error,
  reload,
  onUse,
  useLabel = "Use in Video Studio",
  onUseInImage,
  onReuseRecipe,
}) {
  const [importing, setImporting] = useState(false);
  const [scope, setScope] = useState("global");
  const [remote, setRemote] = useState({ kind: "hf", repo: "", revision: "", files: "", url: "" });
  const [notice, setNotice] = useState("");
  const [problems, setProblems] = useState([]);
  const [sourcePath, setSourcePath] = useState("");
  const [busy, setBusy] = useState(new Set());
  const [renaming, setRenaming] = useState(null); // { id, value }
  const [inspected, setInspected] = useState({}); // id → { status, data, error }
  const relinkInput = useRef(null);
  const relinkTarget = useRef(null);

  // Licence gate for the download sources (the Models screen's pre-download gate): a repo or URL
  // that supplies a licence-gated model's weights shows that model's licence notice and an explicit
  // acknowledgment checkbox, and the download is sent with `licenseAcknowledged: true` only once it
  // is ticked. A licence the user already accepted on the Models screen needs no checkbox. The API
  // is the authority: if it refuses a source this catalog does not know as gated, the same gate
  // opens for that source from the refusal.
  const app = useAppContextOptional();
  const models = app?.models;
  const gateModel = useMemo(
    () => licenseGateModelFor({ kind: remote.kind, repo: remote.repo, url: remote.url }, models ?? []),
    [remote.kind, remote.repo, remote.url, models],
  );
  const sourceKey = `${remote.kind}:${remoteImportRepoKey(remote) || (remote.kind === "hf" ? remote.repo : remote.url).trim()}`;
  const [acceptedLicenses, setAcceptedLicenses] = useState({}); // modelId → stored acknowledgment is current
  const [licenseTick, setLicenseTick] = useState({ key: "", acknowledged: false });
  const [licenseRefusal, setLicenseRefusal] = useState(null); // { key, model }
  useEffect(() => {
    if (!gateModel || gateModel.id in acceptedLicenses) return undefined;
    let live = true;
    licenseAcknowledgmentBlocked(gateModel, token)
      .then((blocked) => live && setAcceptedLicenses((current) => ({ ...current, [gateModel.id]: !blocked })))
      .catch(() => live && setAcceptedLicenses((current) => ({ ...current, [gateModel.id]: false })));
    return () => {
      live = false;
    };
  }, [gateModel, acceptedLicenses, token]);
  const refusalHere = licenseRefusal?.key === sourceKey ? licenseRefusal : null;
  const licenseModel = refusalHere ? refusalHere.model : gateModel;
  const licenseGate = Boolean(refusalHere) || (gateModel !== null && acceptedLicenses[gateModel.id] !== true);
  const licenseAcknowledged = licenseGate && licenseTick.key === sourceKey && licenseTick.acknowledged;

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
    const { form, accepted, refused } = refModImportForm(files, { scope, projectId });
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
      const body = { sources: [{ path }] };
      if (scope === "project" && projectId) Object.assign(body, { scope: "project", projectId });
      report(await refModsApi.importFiles(body, token));
      setSourcePath("");
      reload?.();
    } catch (err) {
      report({ rejected: err.context?.rejected ?? [] });
      if (!err.context?.rejected?.length) setProblems([errorMessage(err, "Couldn't import from that path.")]);
    } finally {
      setImporting(false);
    }
  }

  async function importRemote() {
    const problem = remoteImportError(remote);
    if (problem) {
      setProblems([problem]);
      return;
    }
    setImporting(true);
    try {
      const response = await refModsApi.importFiles(
        remoteImportBody({ ...remote, scope, projectId, licenseAcknowledged }),
        token,
      );
      report(response);
      if (response?.job) {
        setNotice(
          `Queued a download import (${response.job.id}); the RefMods appear here once it completes.`,
        );
      }
      setRemote((current) => ({ ...current, files: "", url: "" }));
    } catch (err) {
      if (err?.code === LICENSE_ACK_ERROR_CODE) {
        const model = licenseRefusalModel(err, models) ?? gateModel;
        const name = model?.name ?? model?.id ?? "This source";
        setLicenseRefusal({ key: sourceKey, model });
        setProblems([
          `${name} requires accepting its license before these files are downloaded. Read the license below, tick ` +
            "“I have read and accept this model’s license” and choose Download and import again — or accept it on " +
            "the Models screen.",
        ]);
      } else {
        setProblems([errorMessage(err, "Couldn't queue the download import.")]);
      }
    } finally {
      setImporting(false);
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
    if (!window.confirm(`Delete RefMod “${refMod.name || refMod.id}”? Its saved file is removed.`)) return;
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
      report({}, accepted ? [{ fileName: refMod.name, error: "Choose exactly one .safetensors file to relink." }] : refused);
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
      <div className="refmod-import" aria-label="Import RefMods">
        <label className="refmod-import-scope">
          Import into
          <select
            aria-label="Import into library"
            disabled={importing}
            onChange={(event) => setScope(event.target.value)}
            value={scope}
          >
            <option value="global">Global library (every project)</option>
            <option disabled={!projectId} value="project">
              This project only
            </option>
          </select>
        </label>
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
        <fieldset className="refmod-import-remote" aria-label="Download RefMods">
          <div className="segmented-control compact-segment">
            {[
              ["hf", "Hugging Face"],
              ["url", "URL"],
            ].map(([kind, label]) => (
              <button
                className={remote.kind === kind ? "active" : ""}
                disabled={importing}
                key={kind}
                onClick={() => setRemote((current) => ({ ...current, kind }))}
                type="button"
              >
                {label}
              </button>
            ))}
          </div>
          {remote.kind === "hf" ? (
            <span className="refmod-import-path">
              <input
                aria-label="Hugging Face repo"
                onChange={(event) => setRemote((current) => ({ ...current, repo: event.target.value }))}
                placeholder="owner/repo"
                type="text"
                value={remote.repo}
              />
              <input
                aria-label="Repo revision"
                onChange={(event) => setRemote((current) => ({ ...current, revision: event.target.value }))}
                placeholder="main"
                type="text"
                value={remote.revision}
              />
              <textarea
                aria-label="Repo RefMod files"
                onChange={(event) => setRemote((current) => ({ ...current, files: event.target.value }))}
                placeholder="path/to/name_refmod.safetensors (one per line)"
                rows={2}
                value={remote.files}
              />
            </span>
          ) : (
            <span className="refmod-import-path">
              <input
                aria-label="RefMod URL"
                onChange={(event) => setRemote((current) => ({ ...current, url: event.target.value }))}
                placeholder="https://…/name_refmod.safetensors"
                type="text"
                value={remote.url}
              />
            </span>
          )}
          {licenseGate ? (
            <div aria-label="RefMod download license" className="refmod-import-license">
              {licenseModel ? (
                <p className="training-field-hint">
                  These files supply {licenseModel.name ?? licenseModel.id}&rsquo;s weights.
                </p>
              ) : null}
              <LicenseGateNotice
                acknowledged={licenseAcknowledged}
                credentialRequired={licenseModel?.gated === true}
                host={licenseModel?.credentialHost}
                licenseNotice={licenseModel?.licenseNotice}
                licenseUrl={licenseModel?.licenseUrl}
                onAcknowledgeChange={(checked) => setLicenseTick({ key: sourceKey, acknowledged: checked })}
                onOpenSettings={() => app?.setActiveView?.("Settings")}
                repoUrl={licenseModel?.gated ? (gatedRepoUrl(licenseModel) ?? licenseModel.licenseUrl ?? null) : null}
              />
            </div>
          ) : null}
          <button
            className="secondary-action"
            disabled={importing || (licenseGate && !licenseAcknowledged)}
            onClick={importRemote}
            type="button"
          >
            Download and import
          </button>
        </fieldset>
        <p className="training-field-hint">
          Portable RefMods (upstream ComfyUI-MiniMaxH3Mod or community .safetensors files, with an optional legacy
          .json sidecar) are checked before anything is saved and copied in — the original file is never moved or
          changed. Paths must be inside the RefMod data folder or a configured models folder. Downloads list the
          repo's RefMod files explicitly; RefLoRA bundles are not RefMods.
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
                  {refMod.scope === "project" ? <span className="refmod-badge">This project</span> : null}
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
                  {onUseInImage ? (
                    <button className="primary-action" disabled={!availability.usable} onClick={() => onUseInImage(refMod)} type="button">
                      Use in Image Studio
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
