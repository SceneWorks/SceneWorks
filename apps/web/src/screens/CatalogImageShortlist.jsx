import React, { useEffect, useRef, useState } from "react";
import { isAbortError } from "../api.js";
import { catalogsApi } from "../api/catalogsResources.js";

const omittedReason = {
  missing: "Source missing",
  changed: "Source changed since review",
  unreadable: "Source could not be read",
  duplicate_content: "Duplicate image",
};

function captionLabel(row) {
  const labels = [row.hasCaption ? "Caption present" : "Missing caption"];
  if (row.namedCaptionCount) {
    labels.push(`${row.namedCaptionCount} named`);
  }
  if (row.invalidSidecars.length) {
    labels.push(`Could not import ${row.invalidSidecars.map((extension) => `.${extension}`).join(", ")}`);
  }
  return labels.join(" · ");
}

export function CatalogImageShortlist({ catalogId, token, projects }) {
  const [preview, setPreview] = useState(null);
  const [destination, setDestination] = useState({ projectId: "", name: "" });
  const [acknowledgeOmissions, setAcknowledgeOmissions] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [created, setCreated] = useState(null);
  const attempt = useRef(null);
  const activeRequest = useRef(null);

  useEffect(() => () => activeRequest.current?.abort(), []);

  const rows = preview?.rows ?? [];
  const selected = rows.filter((row) => !row.omission);
  const omissions = rows.length - selected.length;
  const withCaptions = selected.filter((row) => row.hasCaption).length;

  async function run(action, send, onSuccess) {
    if (activeRequest.current) return;
    const controller = new AbortController();
    activeRequest.current = controller;
    setBusy(action);
    setError("");
    try {
      const result = await send(controller.signal);
      if (!controller.signal.aborted) onSuccess(result);
    } catch (err) {
      if (!controller.signal.aborted && !isAbortError(err)) {
        if (err?.code === "catalog_image_shortlist_changed") setPreview(null);
        setError(err?.message || "The shortlist request failed. Try again.");
      }
    } finally {
      if (activeRequest.current === controller) {
        activeRequest.current = null;
        if (!controller.signal.aborted) setBusy("");
      }
    }
  }

  function refreshPreview() {
    setCreated(null);
    run("preview", (signal) => catalogsApi.catalogsItemImageShortlistPreview(catalogId, token, {
      method: "POST",
      signal,
    }), (next) => {
      setPreview(next);
      setAcknowledgeOmissions(false);
    });
  }

  function createDataset(event) {
    event.preventDefault();
    if (!preview || !selected.length || (omissions && !acknowledgeOmissions)
      || !destination.projectId || !destination.name.trim()) return;
    const request = { ...destination, name: destination.name.trim(), fingerprint: preview.fingerprint, acknowledgeOmissions };
    const key = JSON.stringify(request);
    if (attempt.current?.request !== key) {
      attempt.current = {
        request: key,
        idempotencyKey: globalThis.crypto?.randomUUID?.() ?? `shortlist-${catalogId}-${Date.now()}`,
      };
    }
    run("copy", (signal) => catalogsApi.catalogsItemImageShortlistMaterialize(catalogId, token, {
      method: "POST",
      signal,
      body: JSON.stringify({ ...request, idempotencyKey: attempt.current.idempotencyKey }),
    }), (result) => {
      setCreated(result.dataset);
      setPreview(null);
    });
  }

  return (
    <section className="catalog-materialize-form" aria-label="Build a dataset from kept images">
      <div className="catalog-section-heading">
        <h4>Build a dataset from kept images</h4>
        <button className="secondary-action" type="button" onClick={refreshPreview} disabled={Boolean(busy)}>
          {busy === "preview" ? "Checking kept images…" : preview ? "Refresh preview" : "Preview kept images"}
        </button>
      </div>
      {created ? <p role="status">Created {created.name} in Training Studio.</p> : null}
      {error ? <p className="field-error" role="alert">{error}</p> : null}
      {preview && !rows.length ? <p role="status">Keep some images to build a dataset.</p> : null}
      {preview && rows.length ? (
        <form noValidate onSubmit={createDataset}>
          <p className="muted">{selected.length} ready to copy · {withCaptions} with captions{omissions ? ` · ${omissions} omitted` : ""}</p>
          <ul className="catalog-shortlist-rows" aria-label="Kept image shortlist">
            {rows.map((row) => (
              <li key={row.recordId}>
                <strong>{row.relativePath}</strong>
                <span className="muted"> · {row.omission ? omittedReason[row.omission] : captionLabel(row)}</span>
              </li>
            ))}
          </ul>
          {omissions ? (
            <label className="settings-field">
              <input type="checkbox" checked={acknowledgeOmissions} disabled={Boolean(busy)}
                onChange={(event) => setAcknowledgeOmissions(event.target.checked)} />
              Copy the available images and leave out the listed omissions
            </label>
          ) : null}
          <div className="catalog-path-input">
            <label className="settings-field">
              <span>Workspace</span>
              <select aria-label="Shortlist workspace" value={destination.projectId} disabled={Boolean(busy)}
                onChange={(event) => setDestination((current) => ({ ...current, projectId: event.target.value }))}>
                <option value="">Choose a workspace</option>
                {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
              </select>
            </label>
            <label className="settings-field">
              <span>Dataset name</span>
              <input aria-label="Shortlist dataset name" value={destination.name} maxLength={120}
                disabled={Boolean(busy)} onChange={(event) => setDestination((current) => ({ ...current, name: event.target.value }))} />
            </label>
          </div>
          <button className="primary-action" disabled={Boolean(busy || !selected.length || !destination.projectId
            || !destination.name.trim() || (omissions && !acknowledgeOmissions))} type="submit">
            {busy === "copy" ? "Copying verified images…" : "Create training dataset"}
          </button>
        </form>
      ) : null}
    </section>
  );
}
