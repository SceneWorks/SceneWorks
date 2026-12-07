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

function pendingKey(catalogId) {
  return `sceneworks.catalog-image-shortlist.pending.v1.${catalogId}`;
}

function readPending(key) {
  try {
    const stored = JSON.parse(window.localStorage.getItem(key) ?? "null");
    if (stored && typeof stored.idempotencyKey === "string" && typeof stored.fingerprint === "string"
      && typeof stored.projectId === "string" && typeof stored.name === "string"
      && typeof stored.acknowledgeOmissions === "boolean") {
      return stored;
    }
  } catch {
    // A malformed or inaccessible recovery record cannot be replayed.
  }
  return null;
}

export function CatalogImageShortlist({ catalogId, token, projects }) {
  const key = pendingKey(catalogId);
  const [pending, setPending] = useState(() => readPending(key));
  const [preview, setPreview] = useState(null);
  const [destination, setDestination] = useState({ projectId: "", name: "" });
  const [acknowledgeOmissions, setAcknowledgeOmissions] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [copyNotFound, setCopyNotFound] = useState(false);
  const [created, setCreated] = useState(null);
  const activeRequest = useRef(null);

  useEffect(() => () => activeRequest.current?.abort(), []);

  const rows = preview?.rows ?? [];
  const selected = rows.filter((row) => !row.omission);
  const omissions = rows.length - selected.length;
  const withCaptions = selected.filter((row) => row.hasCaption).length;

  async function run(action, send, onSuccess, onError) {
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
        onError?.(err);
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

  function finalizePending(body) {
    try {
      if (readPending(key)?.idempotencyKey === body.idempotencyKey) {
        window.localStorage.removeItem(key);
      }
    } catch {
      // If removal fails, replaying the same key still returns the same dataset.
    }
    setPending(null);
  }

  function copyDataset(body) {
    setCopyNotFound(false);
    run("copy", (signal) => catalogsApi.catalogsItemImageShortlistMaterialize(catalogId, token, {
      method: "POST",
      signal,
      body: JSON.stringify(body),
    }), (result) => {
      finalizePending(body);
      setCreated(result.dataset);
      setPreview(null);
    }, (err) => {
      if (err?.status === 404) {
        setCopyNotFound(true);
      } else if (err?.code === "catalog_image_shortlist_changed" || err?.status === 400) {
        // The server definitively declined the copy before publishing it.
        finalizePending(body);
        setPreview(null);
      }
    });
  }

  function chooseAnotherWorkspace() {
    if (!pending || activeRequest.current) return;
    finalizePending(pending);
    setPreview(null);
    setDestination({ projectId: "", name: pending.name });
    setCopyNotFound(false);
    setError("");
  }

  function createDataset(event) {
    event.preventDefault();
    if (activeRequest.current || pending || !preview || !selected.length
      || (omissions && !acknowledgeOmissions) || !destination.projectId || !destination.name.trim()) return;
    const existing = readPending(key);
    if (existing) {
      setPending(existing);
      return;
    }
    const body = {
      ...destination,
      name: destination.name.trim(),
      fingerprint: preview.fingerprint,
      acknowledgeOmissions,
      idempotencyKey: globalThis.crypto?.randomUUID?.() ?? `shortlist-${catalogId}-${Date.now()}`,
    };
    try {
      window.localStorage.setItem(key, JSON.stringify(body));
    } catch {
      setError("Could not save a retry for this copy. Free up local app storage and try again.");
      return;
    }
    setPending(body);
    copyDataset(body);
  }

  return (
    <section className="catalog-materialize-form" aria-label="Build a dataset from kept images">
      <div className="catalog-section-heading">
        <h4>Build a dataset from kept images</h4>
        {pending ? (
          <button className="primary-action" type="button" onClick={() => copyDataset(pending)} disabled={Boolean(busy)}>
            {busy === "copy" ? "Copying verified images…" : "Retry dataset copy"}
          </button>
        ) : (
          <button className="secondary-action" type="button" onClick={refreshPreview} disabled={Boolean(busy)}>
            {busy === "preview" ? "Checking kept images…" : preview ? "Refresh preview" : "Preview kept images"}
          </button>
        )}
      </div>
      {created ? <p role="status">Created {created.name} in Training Studio.</p> : null}
      {error ? <p className="field-error" role="alert">{error}</p> : null}
      {pending && !busy ? <p role="status">SceneWorks has not confirmed the copy for {pending.name}. Retry to recover its result.</p> : null}
      {pending && !busy && copyNotFound ? (
        <>
          <p className="muted">A previous attempt may have created a dataset. Choosing another workspace clears this retry so you can start a new copy.</p>
          <button className="secondary-action" type="button" onClick={chooseAnotherWorkspace}>Choose another workspace</button>
        </>
      ) : null}
      {!pending && preview && !rows.length ? <p role="status">Keep some images to build a dataset.</p> : null}
      {!pending && preview && rows.length ? (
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
