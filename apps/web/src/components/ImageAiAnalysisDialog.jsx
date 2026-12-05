import React, { useEffect, useId, useState } from "react";
import { AI_ANALYSIS_INTERPRETATIONS, fetchImageAiDiagnostic } from "../imageAiAnalysis.js";
import { Modal } from "./Modal.jsx";
import "./imageAiAnalysis.css";

const DIAGNOSTICS = Object.freeze([
  { id: "base", label: "Analyzed image", alt: "Image as analyzed by the detector" },
  { id: "residual", label: "High-pass residual", alt: "High-pass residual over the analyzed image", overlay: true },
  { id: "spectrum", label: "FFT spectrum", alt: "Two-dimensional frequency spectrum" },
  { id: "ela", label: "Error Level Analysis", alt: "Differences after JPEG recompression" },
  { id: "region", label: "Regional evidence", alt: "Regional detector evidence over the analyzed image", overlay: true },
]);

function useDiagnosticImage(path, token) {
  const [image, setImage] = useState(null);
  useEffect(() => {
    setImage(null);
    if (!path) return undefined;
    const controller = new AbortController();
    const { signal } = controller;
    let url;
    fetchImageAiDiagnostic(path, token, signal)
      .then((blob) => {
        if (signal.aborted) return;
        url = URL.createObjectURL(blob);
        setImage({ path, url });
      })
      .catch(() => {
        if (!signal.aborted) setImage({ path, error: true });
      });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [path, token]);
  return image?.path === path ? image : null;
}

function AnalysisDiagnostics({ diagnostics, token }) {
  const [view, setView] = useState(DIAGNOSTICS[0]);
  const base = useDiagnosticImage(diagnostics.base, token);
  const diagnostic = useDiagnosticImage(view.id === "base" ? null : diagnostics[view.id], token);
  const visible = view.id === "base" ? base : diagnostic;
  const image = view.overlay ? base : visible;
  return (
    <section className="image-ai-diagnostics" aria-label="Image diagnostics">
      <div className="image-ai-diagnostic-controls" role="group" aria-label="Diagnostic view">
        {DIAGNOSTICS.filter(({ id }) => diagnostics[id]).map((item) => (
          <button aria-pressed={view === item} key={item.id} onClick={() => setView(item)} type="button">
            {item.label}
          </button>
        ))}
      </div>
      <div className="image-ai-diagnostic-stage">
        {image?.error || visible?.error ? (
          <p role="alert">Could not load this diagnostic image.</p>
        ) : image?.url && visible?.url ? (
          <div className="image-ai-diagnostic-image">
            <img alt={view.overlay ? "" : view.alt} src={image.url} />
            {view.overlay ? <img alt={view.alt} className="image-ai-diagnostic-overlay" src={visible.url} /> : null}
          </div>
        ) : (
          <p role="status">Loading diagnostic…</p>
        )}
      </div>
    </section>
  );
}

function AnalysisScore({ entry, label, pending, onRetry }) {
  const { status, result, error } = entry;
  return (
    <section aria-label={label} className="image-ai-analysis-entry">
      {label ? <h3>{label}</h3> : null}
      <div role="status">
        {status === "running" ? <p>Analyzing image…</p> : null}
        {result ? (
          <div className="image-ai-analysis-summary">
            <p>
              <span>AI evidence score</span>
              <strong>{result.score.toLocaleString(undefined, { maximumFractionDigits: 1 })} <span>/ 100</span></strong>
            </p>
            <div>
              <p><strong>{AI_ANALYSIS_INTERPRETATIONS[result.interpretation]}</strong></p>
              <p>Detector {result.detectorVersion}</p>
            </div>
          </div>
        ) : null}
      </div>
      {status === "failed" ? (
        <div className="image-ai-analysis-failure">
          <div role="alert">
            <p><strong>Analysis failed</strong></p>
            <p>{error?.message || "The analysis job could not finish."}</p>
          </div>
          <button disabled={pending} onClick={onRetry} type="button">Try again</button>
        </div>
      ) : null}
    </section>
  );
}

export function ImageAiAnalysisDialog({ run, token, onClose, onRetry }) {
  const titleId = useId();
  const [selected, linkedOriginal] = run.analyses;
  const pending = run.analyses.some(({ status }) => status === "running");
  return (
    <Modal className="image-ai-analysis-modal" labelledBy={titleId} onClose={onClose}>
      <header>
        <div>
          <h2 id={titleId}>Analyze for AI</h2>
          {run.sourceName ? <p title={run.sourceName}>{run.sourceName}</p> : null}
        </div>
        <button onClick={onClose} type="button">{pending ? "Cancel analysis" : "Close"}</button>
      </header>
      {linkedOriginal ? (
        <div className="image-ai-analysis-comparison">
          <AnalysisScore entry={selected} label="Saved edit" pending={pending} onRetry={() => onRetry(0)} />
          <AnalysisScore entry={linkedOriginal} label="Linked original" pending={pending} onRetry={() => onRetry(1)} />
        </div>
      ) : (
        <AnalysisScore entry={selected} pending={pending} onRetry={() => onRetry(0)} />
      )}
      {selected.result ? (
        <div className="image-ai-analysis-entry">
          {linkedOriginal ? <h3>Saved edit diagnostics</h3> : null}
          <AnalysisDiagnostics diagnostics={selected.result.diagnostics} token={token} />
        </div>
      ) : null}
    </Modal>
  );
}
