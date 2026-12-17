import React, { useState } from "react";
import { AssetMedia, assetUrl } from "../../components/assetMedia.jsx";
import { WorkerProgressCard } from "../../components/WorkerProgressCard.jsx";
import { errorMessage } from "../../errorMessage.js";
import { terminalStatuses } from "../../jobTypes.js";
import {
  formatVideoWindowDuration, planVideoWindows, videoWindowsEditError, videoWindowsRunSettings,
} from "../../videoWindows.js";
import { jobVideoResultAssets } from "./videoTierHelpers.js";
import { VideoWindowEditor } from "./VideoWindowEditor.jsx";

function WindowReview({ projectId, job, previewWindow }) {
  const [unavailable, setUnavailable] = useState(false);
  const url = `/api/v1/projects/${encodeURIComponent(projectId)}/long-video/${encodeURIComponent(job.id)}/preview`;
  return (
    <div className="video-window-preview">
      <p className="field-hint">Window {previewWindow + 1} preview before blending.</p>
      {unavailable ? (
        <p role="status">This preview is unavailable. Review the newest attempt or generate another window preview.</p>
      ) : (
        <AssetMedia asset={{ id: job.id, type: "video", url }} poster={undefined}
          aria-label={`Window ${previewWindow + 1} preview`} onError={() => setUnavailable(true)} />
      )}
    </div>
  );
}

function LongVideoRun({ projectId, job, successor, assets, jobAction, onSelectJob, onPreview, onOpenQueue }) {
  const original = job.payload.advanced.videoWindows;
  const [draft, setDraft] = useState(original);
  const run = job.result?.longVideo;
  const [windowIndex, setWindowIndex] = useState(run?.previewWindow ?? original.pauseAfterWindow ?? 0);
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState("");
  const terminal = terminalStatuses.has(job.status);
  const paused = job.status === "interrupted" && run?.status === "paused";
  const complete = job.status === "completed" && run?.status === "complete";
  const output = complete && job.result?.assetIds?.length ? jobVideoResultAssets(job, assets)[0] : null;
  const { plan } = planVideoWindows(original, {
    steps: Math.max(Number(job.payload.advanced.steps) || 50, (original.handoffStep ?? 0) + 1),
    model: job.payload.model,
    fps: Number(job.payload.fps) || 24,
    noAudio: job.payload.advanced.noAudio === true,
  });
  const count = run?.windowCount ?? plan?.count;
  const selected = Math.min(Math.max(windowIndex, 0), (count ?? 1) - 1);
  const settingsError = count ? videoWindowsEditError(draft, count) : "This saved run has no available window plan.";
  const canRetry = terminal && !successor && !submitting && !settingsError;
  const previewWindow = paused && !successor && Number.isInteger(run.previewWindow) ? run.previewWindow : null;

  async function queueAttempt(preview) {
    if (!canRetry) return;
    setActionError("");
    setSubmitting(true);
    try {
      const next = await jobAction(job, "retry", {
        body: {
          payloadChanges: {
            advanced: {
              ...job.payload.advanced,
              videoWindows: videoWindowsRunSettings(draft, preview ? { window: selected } : null),
            },
          },
        },
      });
      if (next?.id) onSelectJob(next.id);
      else setActionError("The attempt could not be queued. Check the job error or select the latest attempt.");
    } catch (error) {
      setActionError(errorMessage(error, "Could not queue another attempt."));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <>
      <WorkerProgressCard job={job} onCancel={(item) => jobAction(item, "cancel")} onOpenQueue={onOpenQueue} />
      {run ? (
        <p className="field-hint">
          {run.earlyWindows ?? 0} of {count ?? "—"} windows prepared · {run.blendSteps ?? 0} blended steps · {run.reusedCheckpoints ?? 0} checkpoints reused.
        </p>
      ) : null}
      {previewWindow != null ? <WindowReview projectId={projectId} job={job} previewWindow={previewWindow} /> : null}
      {paused && !successor && previewWindow == null ? <p role="status">Paused at a saved checkpoint. Resume to finish the video.</p> : null}
      {complete ? (
        <p className="field-hint">Finished video · {run.frameCount.toLocaleString()} frames · {formatVideoWindowDuration(run.frameCount, plan?.fps)} · {run.audioSampleCount.toLocaleString()} audio samples.</p>
      ) : null}
      {output ? (
        <div className="h3-sequence-actions">
          <button className="secondary-action" type="button" onClick={() => onPreview(output, [output])}>Play completed video</button>
          <a className="secondary-action" href={assetUrl(output)} download>Download video</a>
        </div>
      ) : null}
      {successor ? (
        <p role="status">
          A newer attempt uses this run’s checkpoints.{" "}
          <button type="button" className="secondary-action" onClick={() => onSelectJob(successor.id)}>Open newer attempt</button>
        </p>
      ) : null}
      {terminal && !successor ? (
        <>
          {count ? <VideoWindowEditor settings={draft} onChange={setDraft} count={count} windowIndex={selected}
            onSelectWindow={setWindowIndex} plan={plan} disabled={submitting} /> : null}
          <p className="field-hint">
            {complete
              ? "Edits render a new take. The finished video stays in your project."
              : "Changing a window’s prompt or seed rebuilds its dependent work. Compatible checkpoints are reused."}
          </p>
          <div className="h3-sequence-actions">
            <button className="secondary-action" type="button" disabled={!canRetry} onClick={() => queueAttempt(true)}>
              {submitting ? "Queueing…" : "Review selected window"}
            </button>
            <button className="prompt-cta" type="button" disabled={!canRetry} onClick={() => queueAttempt(false)}>
              {complete ? "Render a new take" : "Resume final render"}
            </button>
          </div>
          {settingsError ? <p role="alert">{settingsError}</p> : null}
        </>
      ) : null}
      {actionError ? <p role="alert">{actionError}</p> : null}
    </>
  );
}

export function LongVideoReviewPanel({ projectId, jobs, assets, selectedJobId, onSelectJob, jobAction, onPreview, onOpenQueue, history = null }) {
  const job = jobs.find(({ id }) => id === selectedJobId) ?? jobs[0];
  const successor = job && jobs.find((candidate) => candidate.sourceJobId === job.id &&
    candidate.payload.longVideoRevision > job.payload.longVideoRevision);
  return (
    <section className="h3-sequence-panel" aria-label="Continuous video review">
      {job ? (
        <>
          <label className="studio-field">
            Render attempt
            <select value={job.id} onChange={(event) => onSelectJob(event.target.value)}>
              {jobs.map((item) => (
                <option value={item.id} key={item.id}>
                  {item.payload.prompt?.slice(0, 60) || "Continuous video"} · {item.result?.longVideo?.status === "paused" ? "Paused for review" : item.status} · Attempt {item.payload.longVideoRevision ?? 1}
                </option>
              ))}
            </select>
          </label>
          <LongVideoRun key={job.id} projectId={projectId} job={job} successor={successor} assets={assets} jobAction={jobAction}
            onSelectJob={onSelectJob} onPreview={onPreview} onOpenQueue={onOpenQueue} />
        </>
      ) : <p className="field-hint" role="status">
        {history?.loading ? "Loading saved attempts…" : "Start a continuous video or review a window to see its progress here."}
      </p>}
      {history?.error ? (
        <p role="alert">{history.error}{" "}<button type="button" className="secondary-action" onClick={history.retryHistory}>Retry history</button></p>
      ) : null}
      {history?.loadOlder ? (
        <button type="button" className="secondary-action" disabled={history.loadingOlder} onClick={history.loadOlder}>
          {history.loadingOlder ? "Loading attempts…" : "Load older runs"}
        </button>
      ) : null}
    </section>
  );
}
