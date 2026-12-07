import React, { useEffect, useRef, useState } from "react";
import { isAbortError } from "../api.js";
import { catalogsApi } from "../api/catalogsResources.js";

const ended = new Set(["failed", "canceled", "interrupted"]);
const terminal = new Set(["completed", ...ended]);

export function CatalogVideoCaption({ catalogId, record, token }) {
  const hash = record.metadata.acquisition.contentHash;
  return <ShotCaption key={JSON.stringify([catalogId, record.id, hash])}
    catalogId={catalogId} record={record} token={token} />;
}

function ShotCaption({ catalogId, record, token }) {
  const [caption, setCaption] = useState(null);
  const [draft, setDraft] = useState(null);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [queued, setQueued] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const reading = useRef(null);
  const writing = useRef(null);
  const waiting = Boolean(queued || (caption?.jobStatus && !terminal.has(caption.jobStatus)));

  useEffect(() => () => writing.current?.abort(), []);

  useEffect(() => {
    const controller = new AbortController();
    reading.current = controller;
    let timer;
    async function load() {
      if (controller.signal.aborted) return;
      try {
        const next = await catalogsApi.videoCaption(catalogId, record.id, token, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setCaption(next);
        setQueued(false);
        if (next.jobStatus && !terminal.has(next.jobStatus)) timer = setTimeout(load, 1300);
      } catch (err) {
        if (!isAbortError(err) && !controller.signal.aborted) {
          setError(err?.message || "Could not load the clip caption.");
        }
      }
    }
    void load();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [catalogId, record.id, token, refresh]);

  const effective = caption?.manual ?? caption?.generated ?? "";

  async function update(method, values) {
    if (writing.current) return;
    // Fence the outstanding read before sending the write. Even a transport
    // that delivers a response after abort cannot apply the old document.
    reading.current?.abort();
    const controller = new AbortController();
    writing.current = controller;
    setSaving(true);
    setError("");
    try {
      const next = await catalogsApi.videoCaption(catalogId, record.id, token, {
        method,
        body: JSON.stringify({ expectedContentHash: record.metadata.acquisition.contentHash, ...values }),
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      if (method === "POST") {
        setQueued(true);
      } else {
        setCaption(next);
        setDraft((current) => current === draft ? null : current);
      }
    } catch (err) {
      if (!controller.signal.aborted && !isAbortError(err)) {
        setError(err?.message || "Could not update the clip caption.");
      }
    } finally {
      if (!controller.signal.aborted) {
        writing.current = null;
        setSaving(false);
        setRefresh((value) => value + 1);
      }
    }
  }

  return (
    <div className="catalog-materialize-form" aria-label="Clip caption">
      <label className="settings-field"><span>Clip caption</span>
        <textarea rows={3} maxLength={8000} value={draft ?? effective}
          onChange={(event) => setDraft(event.target.value)} placeholder="Describe the subject and its motion" />
      </label>
      <div className="catalog-record-review-actions">
        <button className="secondary-action" type="button" disabled={!caption || draft === null || saving}
          onClick={() => void update("PUT", { text: draft })}>Save caption</button>
        <button className="secondary-action" type="button"
          disabled={saving || waiting || (record.metadata.videoShot.endFrame - record.metadata.videoShot.startFrame < 2)}
          onClick={() => void update("POST", {})}>
          {ended.has(caption?.jobStatus) ? "Retry motion description" : "Generate motion description"}
        </button>
        {caption?.manual != null && caption?.generated ? (
          <button className="secondary-action" type="button" disabled={saving}
            onClick={() => void update("PUT", { text: null })}>Use generated caption</button>
        ) : null}
      </div>
      {waiting ? <p role="status">Motion description queued…</p> : null}
      {caption?.manual != null && caption?.generated ? <p className="muted">Generated suggestion: {caption.generated}</p> : null}
      {error || caption?.jobError ? <p className="field-error" role="alert">{error || caption.jobError}</p> : null}
    </div>
  );
}
