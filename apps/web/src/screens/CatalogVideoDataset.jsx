import React, { useEffect, useRef, useState } from "react";
import { isAbortError } from "../api.js";
import { catalogsApi } from "../api/catalogsResources.js";
import { videoDatasetExportUrl } from "../api/catalogsMedia.js";

const initialProfile = {
  target: "ltx25",
  geometry: { width: 512, height: 512, frames: 49, fps: 24 },
  trimEnd: true,
  perSourceCap: null,
};

const omissions = {
  unavailable: "Source unavailable or changed",
  too_short: "Too short for this profile",
  end_trim_required: "Longer than this profile. Enable end trim.",
  source_cap: "Above the per-source limit",
  missing_audio: "No source audio in this range",
  unreadable_audio: "Audio could not be read",
};

function requestOptions(method, body, signal) {
  return { method, body: JSON.stringify(body), signal };
}

function pendingRequest(key) {
  try {
    const value = JSON.parse(window.localStorage.getItem(key) || "null");
    if (value?.idempotencyKey && value?.fingerprint && value?.profile && value?.projectId) return value;
  } catch {
    // A stale or inaccessible local record cannot be replayed.
  }
  return null;
}

function time(us) {
  return `${(us / 1_000_000).toFixed(3)}s`;
}

export function CatalogVideoDataset({ catalogId, token, projects }) {
  const key = `sceneworks.catalog-video-dataset.pending.v1.${catalogId}`;
  const [profile, setProfile] = useState(initialProfile);
  const [preview, setPreview] = useState(null);
  const [pending, setPending] = useState(() => pendingRequest(key));
  const [created, setCreated] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const currentRequest = useRef(null);
  useEffect(() => () => currentRequest.current?.abort(), []);

  const rows = preview?.rows ?? [];
  const ready = rows.filter((row) => !row.omission);
  const omitted = rows.length - ready.length;
  const uncaptioned = ready.filter((row) => !row.caption.trim()).length;

  function changeProfile(patch) {
    setProfile({ ...profile, ...patch });
    setPreview(null);
    setError("");
  }

  async function run(action, send, finish) {
    if (currentRequest.current) return;
    const controller = new AbortController();
    currentRequest.current = controller;
    setBusy(action);
    setError("");
    try {
      const result = await send(controller.signal);
      if (!controller.signal.aborted) finish(result);
    } catch (err) {
      if (!controller.signal.aborted && !isAbortError(err)) {
        setError(err?.message || "The video dataset request failed.");
        if (action === "build" && err?.status === 409) {
          // A source or caption can change after preview. Keep the retry key
          // until the user explicitly chooses to build a refreshed shortlist.
          setPreview(null);
        }
      }
    } finally {
      if (currentRequest.current === controller) {
        currentRequest.current = null;
        if (!controller.signal.aborted) setBusy("");
      }
    }
  }

  function clearPending() {
    try {
      window.localStorage.removeItem(key);
    } catch {
      // Replay remains idempotent even if local storage cannot be cleared.
    }
    setPending(null);
  }

  function build(body) {
    void run("build", (signal) => catalogsApi.videoDatasetBuild(catalogId, token, requestOptions("POST", body, signal)),
      (result) => {
        clearPending();
        setPreview(null);
        setCreated(result.dataset);
      });
  }

  function confirm(event) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const body = {
      projectId: String(form.get("project") || ""),
      name: String(form.get("name") || "").trim(),
      fingerprint: preview.fingerprint,
      profile: preview.profile,
      acknowledgeOmissions: form.has("omissions"),
      acknowledgeUncaptioned: form.has("uncaptioned"),
      idempotencyKey: globalThis.crypto?.randomUUID?.() || `video-dataset-${catalogId}-${Date.now()}`,
    };
    if (!body.projectId || !body.name || (omitted && !body.acknowledgeOmissions)
      || (uncaptioned && !body.acknowledgeUncaptioned)) return;
    try {
      window.localStorage.setItem(key, JSON.stringify(body));
    } catch {
      // The current session can still replay the same request if needed.
    }
    setPending(body);
    build(body);
  }

  return (
    <section className="catalog-materialize-form" aria-label="Build a video training dataset">
      <div className="catalog-section-heading"><h4>Build a video training dataset</h4></div>
      {created ? <p role="status">Created {created.name} in Training Studio.{" "}
        <a href={videoDatasetExportUrl(created.projectId, created.id)} download>Download MP4 and TXT</a>
      </p> : null}
      {error ? <p className="field-error" role="alert">{error}</p> : null}
      {pending && !busy ? (
        <div className="catalog-section-heading">
          <p>Retry {pending.name} to recover the result of the previous build.</p>
          <button className="primary-action" type="button" onClick={() => build(pending)}>Retry video dataset build</button>
          <button className="secondary-action" type="button" onClick={clearPending}>Start a new preview</button>
        </div>
      ) : null}
      {!pending ? (
        <form className="catalog-path-input" onSubmit={(event) => {
          event.preventDefault();
          void run("preview", (signal) => catalogsApi.videoDatasetPreview(
            catalogId, token, requestOptions("POST", profile, signal),
          ), setPreview);
        }}>
          <label className="settings-field">
            <span>Target</span>
            <select value={profile.target} disabled={Boolean(busy)} onChange={(event) => changeProfile({ target: event.target.value })}>
              <option value="ltx25">LTX‑2.5 video LoRA (source audio required)</option>
              <option value="portable_mp4">MP4 and captions (audio optional)</option>
            </select>
          </label>
          {[
            ["width", "Width", 2, 2048],
            ["height", "Height", 2, 2048],
            ["frames", "Frames", 2, 1025],
            ["fps", "FPS", 1, 60],
          ].map(([field, label, min, max]) => (
            <label className="settings-field" key={field}>
              <span>{label}</span>
              <input type="number" required disabled={Boolean(busy)}
                min={min} max={max} value={Number.isFinite(profile.geometry[field]) ? profile.geometry[field] : ""}
                onChange={(event) => changeProfile({ geometry: { ...profile.geometry, [field]: event.target.valueAsNumber } })} />
            </label>
          ))}
          <label className="settings-field">
            <span>Clips per source</span>
            <input type="number" min={1} max={500} disabled={Boolean(busy)} placeholder="No limit"
              value={profile.perSourceCap ?? ""}
              onChange={(event) => changeProfile({ perSourceCap: event.target.value ? event.target.valueAsNumber : null })} />
          </label>
          <label className="settings-field">
            <input type="checkbox" checked={profile.trimEnd} disabled={Boolean(busy)}
              onChange={(event) => changeProfile({ trimEnd: event.target.checked })} />
            Trim longer clips at the end
          </label>
          <button className="secondary-action strong" disabled={Boolean(busy)} type="submit">
            {busy === "preview" ? "Checking kept clips…" : preview ? "Refresh preview" : "Preview kept clips"}
          </button>
        </form>
      ) : null}
      {busy ? <button className="secondary-action" type="button" onClick={() => {
        currentRequest.current?.abort();
        currentRequest.current = null;
        setBusy("");
      }}>{busy === "build" ? "Cancel encoding" : "Cancel preview"}</button> : null}
      {preview && !pending && !rows.length ? <p role="status">Keep some clips to build a dataset.</p> : null}
      {preview && !pending && rows.length ? (
        <form key={preview.fingerprint} onSubmit={confirm}>
          <p>{ready.length} ready · {omitted} omitted · {uncaptioned} without captions</p>
          <p className="muted">{preview.profile.geometry.frames} frames · {preview.profile.geometry.fps} FPS · {preview.profile.geometry.width} × {preview.profile.geometry.height}</p>
          <ul className="catalog-shortlist-rows" aria-label="Kept video clips">
            {rows.map((row) => (
              <li key={row.recordId}>
                <strong>{row.relativePath}</strong>
                {row.shot ? <span> · {time(row.shot.startUs)}–{time(row.shot.endUs)}</span> : null}
                <span className="muted"> · {row.omission ? omissions[row.omission] : row.hasAudio ? "Source audio" : "No audio"}</span>
                {!row.omission && row.outputRange?.endUs < row.shot?.endUs ? <span> · Ends at {time(row.outputRange.endUs)}</span> : null}
                {row.caption ? <p>{row.caption}</p> : <span> · Missing caption</span>}
              </li>
            ))}
          </ul>
          {omitted ? <label className="settings-field"><input name="omissions" type="checkbox" required /> Build without the listed omissions</label> : null}
          {uncaptioned ? <label className="settings-field"><input name="uncaptioned" type="checkbox" required /> Include clips without captions</label> : null}
          <div className="catalog-path-input">
            <label className="settings-field"><span>Video dataset workspace</span>
              <select name="project" required>
                <option value="">Choose a workspace</option>
                {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
              </select>
            </label>
            <label className="settings-field"><span>Video dataset name</span><input name="name" required maxLength={120} /></label>
          </div>
          <button className="primary-action" type="submit" disabled={!ready.length || Boolean(busy)}>Create video training dataset</button>
        </form>
      ) : null}
    </section>
  );
}
