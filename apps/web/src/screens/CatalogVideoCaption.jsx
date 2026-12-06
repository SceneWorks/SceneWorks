import React, { useEffect, useState } from "react";
import { isAbortError } from "../api.js";
import { catalogsApi } from "../api/catalogsResources.js";

const terminal = new Set(["completed", "failed", "canceled", "interrupted"]);

export function CatalogVideoCaption({ catalogId, record, token }) {
  const [caption, setCaption] = useState(null);
  const [draft, setDraft] = useState(null);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [queued, setQueued] = useState(false);
  const waiting = Boolean(queued || (caption?.jobStatus && !terminal.has(caption.jobStatus)));

  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function load() {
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
  }, [catalogId, record.id, token, queued]);

  const effective = caption?.manual ?? caption?.generated ?? "";

  async function update(method, values) {
    setSaving(true);
    setError("");
    try {
      const next = await catalogsApi.videoCaption(catalogId, record.id, token, {
        method,
        body: JSON.stringify({ expectedContentHash: record.metadata.acquisition.contentHash, ...values }),
      });
      if (method === "POST") {
        setQueued(true);
      } else {
        setCaption(next);
        setDraft(null);
      }
    } catch (err) {
      setError(err?.message || "Could not update the clip caption.");
    } finally {
      setSaving(false);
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
          onClick={() => void update("POST", {})}>Generate motion description</button>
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
