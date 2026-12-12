import React, { useCallback, useEffect, useRef, useState } from "react";
import { isAbortError } from "../api.js";
import { catalogsApi } from "../api/catalogsResources.js";
import { formatCatalogVideoTime } from "./CatalogVideoShotEditor.jsx";

export const VIDEO_QUALITY_FLAGS = [
  ["blur", "Blur"],
  ["still", "Low motion"],
  ["black", "Black frames"],
  ["frozen", "Frozen frames"],
  ["silence", "Mostly silent"],
  ["lowSound", "Low sound"],
  ["letterbox", "Letterbox or pillarbox"],
  ["overlay", "Possible overlay or subtitles"],
  ["duplicateFrames", "Repeated frames"],
  ["compression", "Possible compression blocking"],
  ["transition", "Possible missed transition"],
  ["repeatedTake", "Similar takes"],
];

const count = (value) => Number(value ?? 0).toLocaleString();
const percent = (value) => Number.isFinite(value) ? `${Math.round(value * 100)}%` : null;
const measurementLabels = [
  ["blurWidthPx", "Blur edge width", (value) => `${value.toFixed(1)} px`],
  ["lowMotionFraction", "Time with low motion", percent],
  ["longestFreezeSeconds", "Longest frozen span", (value) => `${value.toFixed(2)} s`],
  ["blackFraction", "Time with black frames", percent],
  ["letterboxFraction", "Time with visible bars", percent],
  ["duplicateFrameFraction", "Time with repeated frames", percent],
  ["blockScore", "Blocking score", (value) => value.toFixed(1)],
];

export function CatalogVideoQualityFilter({ value, onChange }) {
  return (
    <label className="settings-field">
      <span>Shot quality</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="">All findings</option>
        {VIDEO_QUALITY_FLAGS.map(([flag, label]) => <option key={flag} value={flag}>{label}</option>)}
        <option value="status:unmeasured">Not checked</option>
        <option value="status:partial">Some measurements unavailable</option>
        <option value="status:unavailable">Shot unavailable</option>
        <option value="audio:noTrack">No audio track</option>
        <option value="audio:unmeasured">Audio could not be measured</option>
        <option value="audio:silent">Silent throughout</option>
      </select>
    </label>
  );
}

export function CatalogVideoQualityControls({ catalogId, token, onComplete }) {
  const [status, setStatus] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const actionRef = useRef(null);
  const priorRef = useRef(null);
  const requestVersion = useRef(0);
  const onCompleteRef = useRef(onComplete);
  useEffect(() => { onCompleteRef.current = onComplete; }, [onComplete]);
  useEffect(() => () => actionRef.current?.abort(), []);
  const accept = useCallback((next) => {
    const previous = priorRef.current;
    priorRef.current = next.state;
    setStatus(next);
    if (previous === "running" && next.state === "completed") onCompleteRef.current();
  }, []);

  const running = status?.state === "running";
  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function check() {
      const version = requestVersion.current;
      try {
        const next = await catalogsApi.catalogsItemVideoQuality(catalogId, token, { signal: controller.signal });
        if (controller.signal.aborted || version !== requestVersion.current) return;
        setPollError("");
        accept(next);
        if (next.state === "running") timer = setTimeout(check, 750);
      } catch (err) {
        if (isAbortError(err) || controller.signal.aborted || version !== requestVersion.current) return;
        setPollError(err?.message || "Could not read shot quality.");
        if (priorRef.current === "running") timer = setTimeout(check, 1500);
      }
    }
    if (running) timer = setTimeout(check, 750);
    else check();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [accept, catalogId, running, token]);

  async function act(method) {
    if (method === "POST") requestVersion.current += 1;
    actionRef.current?.abort();
    const controller = new AbortController();
    actionRef.current = controller;
    setBusy(true);
    setError("");
    try {
      const next = await catalogsApi.catalogsItemVideoQuality(catalogId, token, { method, signal: controller.signal });
      if (!controller.signal.aborted && method === "POST") accept(next);
    } catch (err) {
      if (!isAbortError(err) && !controller.signal.aborted) {
        setError(err?.message || "Could not update the shot quality check.");
      }
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <div className="catalog-record-review-actions" aria-label="Shot quality controls">
      <button className="secondary-action" disabled={busy || running} type="button" onClick={() => act("POST")}>Check shot quality</button>
      {running ? <button className="secondary-action" disabled={busy} type="button" onClick={() => act("DELETE")}>Cancel check</button> : null}
      {running ? <span role="status">Checking shots · {count(status.processed)} of {count(status.total)}</span> : null}
      {status?.state === "completed" ? (
        <span role="status">{count(status.processed)} shots checked{status.unavailable ? ` · ${count(status.unavailable)} unavailable` : ""}</span>
      ) : null}
      {status?.state === "interrupted" ? <span role="status">Check interrupted. Previous results remain available.</span> : null}
      {status?.state === "failed" ? <span role="status">Check failed. Try again after the source is available.</span> : null}
      {error ? <span className="notice error" role="alert">{error}</span> : null}
      {pollError ? <span className="notice error" role="alert">{pollError}</span> : null}
    </div>
  );
}

export function CatalogVideoQualityDetails({ record, onGroup, onPreview }) {
  const quality = record.metadata?.videoQuality;
  if (record.metadata?.acquisition?.availability !== "available" || quality?.state === "unavailable") {
    return <p className="muted">{quality?.state === "unavailable" && quality.message ? quality.message : "Shot quality is unavailable."}</p>;
  }
  if (!quality) return <p className="muted">Shot quality has not been checked.</p>;
  const findings = VIDEO_QUALITY_FLAGS.filter(([key]) => quality.flags?.[key] === true);
  const unavailable = VIDEO_QUALITY_FLAGS.filter(([key]) => quality.unavailable?.[key]);
  const measurements = measurementLabels.filter(([key]) => Number.isFinite(quality.measurements?.[key]));
  const measuredAudio = quality.audio?.state === "measured" || quality.audio?.state === "silent";
  const level = Number.isFinite(quality.audio?.rmsDbfs) ? `${quality.audio.rmsDbfs.toFixed(1)} dBFS` : "digital silence";
  return (
    <section aria-label="Shot quality findings">
      <h5>Shot quality findings</h5>
      {findings.length ? (
        <ul>{findings.map(([key, label]) => <li key={key}>{label}</li>)}</ul>
      ) : <p>No findings in measured checks.</p>}
      {quality.audio?.state === "noTrack" ? <p>No audio track.</p> : null}
      {quality.audio?.state === "unmeasured" ? <p>Audio could not be measured.</p> : null}
      {measuredAudio ? <p>Sound level {level} RMS · {percent(quality.audio.silentFraction)} below −50 dBFS</p> : null}
      {measurements.length ? (
        <details><summary>Measurements</summary>
          <dl>{measurements.map(([key, label, format]) => (
            <React.Fragment key={key}>
              <dt>{label}</dt>
              <dd>{format(quality.measurements[key])}</dd>
            </React.Fragment>
          ))}</dl>
        </details>
      ) : null}
      {unavailable.length ? (
        <details><summary>Unavailable measurements ({unavailable.length})</summary>
          <ul>{unavailable.map(([key, label]) => <li key={key}>{label}. {quality.unavailable[key]}</li>)}</ul>
        </details>
      ) : null}
      {Number.isSafeInteger(quality.transitionAtUs) ? (
        <button className="secondary-action" type="button" onClick={() => onPreview(quality.transitionAtUs)}>
          Preview transition at {formatCatalogVideoTime(quality.transitionAtUs)}
        </button>
      ) : null}
      {quality.retakeGroup ? (
        <button className="secondary-action" type="button" onClick={() => onGroup(quality.retakeGroup)}>Show similar takes</button>
      ) : null}
    </section>
  );
}
