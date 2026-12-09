import React from "react";

// SW-7479: a Batch Roulette run's place in Video Studio and Character Studio (usePromptBatchRun): why
// it did not start, the render-cap confirmation, and progress with Stop, Cancel remaining and Clear.
// The wording and classes follow Image Studio's batch run (ImagePromptComposer). `noun` names what
// one render makes ("videos", "images").
export function PromptBatchStatus({ batch, noun }) {
  const { batchRun, progress, error, confirm } = batch;
  if (!batchRun && !error && !confirm) return null;
  return (
    <section aria-label="Batch Roulette run" className="prompt-batch-status">
      {error ? <p className="batch-warning" role="alert">{error}</p> : null}
      {confirm ? (
        <div className="batch-confirm" role="alertdialog" aria-label="Confirm a large batch">
          <span>Queue {confirm.renders} {noun}? That’s a large batch.</span>
          <button className="batch-btn" onClick={batch.confirmRun} type="button">
            Queue {confirm.renders}
          </button>
          <button className="batch-btn ghost" onClick={batch.dismissConfirm} type="button">
            Cancel
          </button>
        </div>
      ) : null}
      {batchRun && progress ? (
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
