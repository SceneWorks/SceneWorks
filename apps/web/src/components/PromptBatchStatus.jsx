import React from "react";
import { BatchConfirm } from "./BatchConfirm.jsx";

// SW-7479: a Batch Roulette run's place in Video, Character and Simple Image Studio
// (usePromptBatchRun): why it did not start, the render-cap confirmation, and progress with Stop,
// Cancel remaining and Clear. The wording and classes follow Image Studio's batch run
// (ImagePromptComposer). `noun` names what one render makes ("videos", "images"). A panel that
// shares its studio's run with other panels (Character Studio) shows the run's controls only where
// it started; elsewhere a short notice names that panel while the run is going.
export function PromptBatchStatus({ batch, noun }) {
  const { batchRun, progress, error, confirm, elsewhere } = batch;
  const running = Boolean(batchRun && progress && (batchRun.submitting || progress.active > 0));
  if ((!batchRun || (elsewhere && !running)) && !error && !confirm) return null;
  return (
    <section aria-label="Batch Roulette run" className="prompt-batch-status">
      {error ? <p className="batch-warning" role="alert">{error}</p> : null}
      {confirm ? (
        <BatchConfirm confirmLabel={`Queue ${confirm.renders}`} onCancel={batch.dismissConfirm} onConfirm={batch.confirmRun}>
          Queue {confirm.renders} {noun}? That’s a large batch.
        </BatchConfirm>
      ) : null}
      {elsewhere ? (
        running ? (
          <p className="batch-run-progress" role="status">
            {batchRun.origin} batch running: {progress.done} of {progress.total}
          </p>
        ) : null
      ) : batchRun && progress ? (
        <div className="batch-run-progress" aria-live="polite">
          <span>
            Batch Roulette:{" "}
            {batchRun.submitting
              ? `Processed ${progress.total - progress.pending}/${progress.total}`
              : `${progress.done}/${progress.total} done`}
            {progress.failed ? ` · ${progress.failed} failed` : ""}
            {!batchRun.submitting && progress.pending ? ` · ${progress.pending} not queued` : ""}
          </span>
          {batchRun.firstError ? (
            <span role="alert">
              First enqueue error: {batchRun.firstError}
              {batchRun.lastError !== batchRun.firstError ? ` · Last enqueue error: ${batchRun.lastError}` : ""}
            </span>
          ) : null}
          {batchRun.submitting ? (
            <button className="batch-btn ghost" onClick={batch.cancel} type="button">
              Stop
            </button>
          ) : progress.active > 0 ? (
            <button className="batch-btn ghost" onClick={batch.cancel} type="button">
              Cancel remaining
            </button>
          ) : (
            <button className="batch-btn ghost" onClick={batch.clear} type="button">
              Clear
            </button>
          )}
        </div>
      ) : null}
    </section>
  );
}
