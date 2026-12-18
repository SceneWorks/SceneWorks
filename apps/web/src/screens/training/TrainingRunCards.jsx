import React from "react";
import { WorkerProgressCard } from "../../components/WorkerProgressCard.jsx";
import { useIrisMetrics } from "../../training/useIrisCurricula.js";
import { isResumableStoppedIrisRun, trainingSampleGroups } from "../../training/trainingRuns.js";
import { IrisRunMetrics } from "./IrisCurriculaOptions.jsx";

// A live Iris run's holdout validation (sc-25689), re-read while it trains.
function LiveIrisMetrics({ job, token, live = true }) {
  return <IrisRunMetrics metrics={useIrisMetrics(job.id, token, { live })} />;
}

export function TrainingRunCards({ jobs, projectId, onCancel, onContinueTraining, onRetry, onResumeIris, canResumeIris, onRemove, removing, removeDisabled = false, onPreview, token, completed = false }) {
  return (
      <div className="training-live-list worker-progress-card-stack">
        {jobs.map((job) => {
          const sampleGroups = trainingSampleGroups(job, projectId);
          // Flatten every sample across cycles so the fullscreen preview can page
          // through the whole run rather than just the clicked group.
          const sampleScope = sampleGroups.flatMap((group) => group.assets);
          return (
            <React.Fragment key={job.id}>
              <WorkerProgressCard
                job={job}
                thumbnailsVariant="image-grid"
                thumbnailGroups={sampleGroups}
                expectedThumbnailCount={4}
                onCancel={onCancel}
                onContinueTraining={onContinueTraining}
                onRetry={isResumableStoppedIrisRun(job) ? undefined : onRetry}
                extraActions={(
                  <>
                    {onResumeIris && isResumableStoppedIrisRun(job) ? (
                      canResumeIris?.(job) === false ? (
                        <span className="training-field-hint">This run's training target is no longer available.</span>
                      ) : (
                        <button className="secondary-action" type="button" onClick={() => onResumeIris(job)}>Resume in New training</button>
                      )
                    ) : null}
                    {onRemove ? (
                      <button className="secondary-action danger" type="button" disabled={removeDisabled || removing?.has(job.id)}
                        onClick={() => onRemove(job)}>{removing?.has(job.id) ? "Removing…" : "Remove"}</button>
                    ) : null}
                  </>
                )}
                onThumbnailClick={onPreview ? (asset) => onPreview(asset, sampleScope) : undefined}
              />
              {job.payload?.plan?.target?.kernel === "iris_train" ? <LiveIrisMetrics job={job} token={token} live={!completed} /> : null}
            </React.Fragment>
          );
        })}
      </div>
  );
}

export function TrainingLiveProgress(props) {
  if (!props.jobs.length) return null;
  return (
    <section className="training-live-panel" aria-label="Active training progress">
      <div className="training-live-title">
        <div><p className="eyebrow">Runs</p><h3>Training in progress</h3></div>
        <span>{props.jobs.length} active</span>
      </div>
      <TrainingRunCards {...props} />
    </section>
  );
}
