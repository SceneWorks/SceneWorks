import React, { useEffect, useMemo, useState } from "react";
import { refModsApi } from "../api/refModsResources.js";
import { useAppContextOptional } from "../context/AppContext.js";
import { errorMessage } from "../errorMessage.js";
import { LICENSE_ACK_ERROR_CODE, licenseAcknowledgmentBlocked } from "../licenseAcknowledgment.js";
import {
  licenseGateModelFor,
  licenseRefusalModel,
  refModImportForm,
  remoteImportBody,
  remoteImportError,
  remoteImportRepoKey,
} from "../refMods.js";
import { Icon } from "./Icons.jsx";
import { LicenseGateNotice, gatedRepoUrl } from "./LicenseGateNotice.jsx";
import { RefModField } from "./RefModField.jsx";
import { RefModGuideLink } from "./RefModGuide.jsx";

const IMPORT_SOURCES = [
  ["files", "Files"],
  ["path", "Path"],
  ["hf", "Hugging Face"],
  ["url", "URL"],
];

// Importing portable RefMod files (SW-6058), on the Models page and where a studio adds a RefMod:
// upstream / community `.safetensors`, with legacy `.json` sidecars, by upload, from a folder on the
// SceneWorks host, from explicit files of a Hugging Face repo or from a URL (those two download in a
// `ref_mod_import` job), into the global library or the active project's. One source at a time.
// In a studio the form stays closed until asked for; `alwaysOpen` (the Models page) has no toggle.
export function RefModImport({ token, projectId = "", reload, alwaysOpen = false }) {
  const [open, setOpen] = useState(alwaysOpen);
  const [source, setSource] = useState("files");
  const remoteSource = source === "hf" || source === "url";
  const [importing, setImporting] = useState(false);
  const [scope, setScope] = useState("global");
  const [remote, setRemote] = useState({ kind: "hf", repo: "", revision: "", files: "", url: "" });
  const [notice, setNotice] = useState("");
  const [problems, setProblems] = useState([]);
  const [sourcePath, setSourcePath] = useState("");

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

  return (
    <div className="refmod-import">
      {alwaysOpen ? null : (
        <button aria-expanded={open} className="secondary-action refmod-import-toggle" onClick={() => setOpen((current) => !current)} type="button">
          <Icon.Plus size={15} />
          Import RefMods
        </button>
      )}
      {open ? (
        <section aria-label="Import RefMods" className="refmod-import-form">
          <div className="refmod-import-head">
            <div className="segmented-control compact-segment" role="group" aria-label="Import from">
              {IMPORT_SOURCES.map(([id, label]) => (
                <button
                  aria-pressed={source === id}
                  className={source === id ? "active" : ""}
                  disabled={importing}
                  key={id}
                  onClick={() => {
                    setSource(id);
                    if (id === "hf" || id === "url") setRemote((current) => ({ ...current, kind: id }));
                  }}
                  type="button"
                >
                  {label}
                </button>
              ))}
            </div>
            <RefModGuideLink section="importing-and-exporting" />
          </div>
          <div className="refmod-fields">
            <RefModField label="Import into">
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
            </RefModField>
            {source === "files" ? (
              <div className="refmod-field refmod-field-wide">
                <span className="field-label">RefMod files</span>
                <label className="secondary-action file-picker-row">
                  {importing ? "Importing…" : "Choose files…"}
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
                <span className="refmod-note">
                  .safetensors files, with their .json sidecars if they have them. Your originals are copied, never changed.
                </span>
              </div>
            ) : null}
            {source === "path" ? (
              <RefModField className="refmod-field-wide" label="File or folder on this machine">
                <input
                  aria-label="Import RefMods from a path"
                  disabled={importing}
                  onChange={(event) => setSourcePath(event.target.value)}
                  placeholder="/path/to/refmods"
                  type="text"
                  value={sourcePath}
                />
                <span className="refmod-note">Must be inside the RefMod data folder or a configured models folder.</span>
              </RefModField>
            ) : null}
            {source === "hf" ? (
              <>
                <RefModField label="Repository">
                  <input
                    aria-label="Hugging Face repo"
                    onChange={(event) => setRemote((current) => ({ ...current, repo: event.target.value }))}
                    placeholder="owner/repo"
                    type="text"
                    value={remote.repo}
                  />
                </RefModField>
                <RefModField label="Revision">
                  <input
                    aria-label="Repo revision"
                    onChange={(event) => setRemote((current) => ({ ...current, revision: event.target.value }))}
                    placeholder="main"
                    type="text"
                    value={remote.revision}
                  />
                </RefModField>
                <RefModField className="refmod-field-wide" label="Files, one per line">
                  <textarea
                    aria-label="Repo RefMod files"
                    onChange={(event) => setRemote((current) => ({ ...current, files: event.target.value }))}
                    placeholder="path/to/name_refmod.safetensors"
                    rows={2}
                    value={remote.files}
                  />
                </RefModField>
              </>
            ) : null}
            {source === "url" ? (
              <RefModField className="refmod-field-wide" label="File URL">
                <input
                  aria-label="RefMod URL"
                  onChange={(event) => setRemote((current) => ({ ...current, url: event.target.value }))}
                  placeholder="https://…/name_refmod.safetensors"
                  type="text"
                  value={remote.url}
                />
              </RefModField>
            ) : null}
          </div>
          {remoteSource && licenseGate ? (
            <div aria-label="RefMod download license" className="refmod-import-license">
              {licenseModel ? (
                <p className="refmod-note">These files supply {licenseModel.name ?? licenseModel.id}&rsquo;s weights.</p>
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
          {source === "path" ? (
            <button className="secondary-action strong" disabled={importing || !sourcePath.trim()} onClick={importPath} type="button">
              {importing ? "Importing…" : "Import from path"}
            </button>
          ) : null}
          {remoteSource ? (
            <button
              className="secondary-action strong"
              disabled={importing || (licenseGate && !licenseAcknowledged)}
              onClick={importRemote}
              type="button"
            >
              Download and import
            </button>
          ) : null}
        </section>
      ) : null}
      {notice ? <p className="refmod-note" role="status">{notice}</p> : null}
      {problems.length ? (
        <ul className="refmod-import-problems" aria-label="RefMod import problems">
          {problems.map((problem) => (
            <li className="inline-warning" key={problem}>{problem}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
