import { useBatchController } from "../../hooks/useBatchController.js";
const loadRuntime = () => import("./imageBatchRuntime.js");
// UI admission stays with the page; a running submission retains none of its
// setters, validation drafts, media, or component state.
export function useImageBatchRun(options) {
  const local = useBatchController({
    activeProject: options.activeProject, jobs: options.jobs, jobAction: options.jobAction,
    cancelJobs: options.cancelJobs,
    batchRun: options.backgroundImageBatch ? undefined : options.batchRun,
    setBatchRun: options.backgroundImageBatch ? undefined : options.setBatchRun,
  });
  const controller = options.backgroundImageBatch ?? local;
  function runBatch(confirmed = false) {
    if (controller.batchRun?.submitting || !options.activeProject) return;
    const error = options.preflightError("batch");
    if (error) { options.setBatchError(error); return; }
    if (!confirmed && options.batchTotal > options.BATCH_RENDER_CAP) {
      options.setBatchConfirmPending(true);
      return;
    }
    options.setBatchError("");
    options.setBatchConfirmPending(false);
    return controller.runBatch(batchRequestPlan(options));
  }
  return { ...controller, runBatch };
}

function batchRequestPlan({
  BATCH_ACTIVE_JOB_LIMIT, batchPrompts, batchVariables, resolutionOptions, sizeEnvelope, batchMegapixels,
  structuredPromptModel, batchJobCount, selectedModel, token,
  buildBatchJobRequest, onMagicExpand, batchExpansion, createImageJob,
  datasetBatch, batchNegativePrompts,
}) {
  return { BATCH_ACTIVE_JOB_LIMIT, batchPrompts, batchVariables, resolutionOptions, sizeEnvelope, batchMegapixels,
    structuredPromptModel, batchJobCount, selectedModel, token,
    buildBatchJobRequest, onMagicExpand, batchExpansion, createImageJob, datasetBatch, batchNegativePrompts, loadRuntime };
}
