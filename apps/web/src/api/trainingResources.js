import { apiFetch } from "../api.js";
import { notifyJobSubmitWarning } from "./jobs.js";

async function submitTrainingEndpoint(path, token, options = {}) {
  const result = await apiFetch(path, token, options);
  if (String(options?.method ?? "").toUpperCase() === "POST") {
    notifyJobSubmitWarning(result);
  }
  return result;
}

// training route ownership. Dynamic path identifiers are encoded as single segments;
// serialized query suffixes and RequestInit (including multipart and abort) stay intact.
export const trainingApi = {
  targets: (token, options = {}) =>
    apiFetch(`/api/v1/training/targets`, token, options),
  presets: (token, options = {}) =>
    apiFetch(`/api/v1/training/presets`, token, options),
  datasets: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets`, token, options),
  dataset: (projectId, datasetId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}`, token, options),
  moveDataset: (projectId, datasetId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/move`, token, options),
  readiness: (projectId, datasetId, querySuffix, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/readiness${querySuffix}`, token, options),
  readinessProgress: (projectId, datasetId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/readiness/progress`, token, options),
  qualityAck: (projectId, datasetId, itemId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/items/${encodeURIComponent(itemId)}/quality-ack`, token, options),
  uploads: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/uploads`, token, options),
  ltxPreparedBundle: (projectId, datasetId, itemId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/items/${encodeURIComponent(itemId)}/ltx-prepared-bundle`, token, options),
  batchRename: (projectId, datasetId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/batch-rename`, token, options),
  captionSidecars: (projectId, datasetId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/caption-sidecars`, token, options),
  captionJobs: (projectId, datasetId, token, options = {}) =>
    submitTrainingEndpoint(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/caption-jobs`, token, options),
  parquetImportJobs: (projectId, datasetId, token, options = {}) =>
    submitTrainingEndpoint(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/parquet-import-jobs`, token, options),
  upscaleJobs: (projectId, datasetId, token, options = {}) =>
    submitTrainingEndpoint(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/upscale-jobs`, token, options),
  analysisJobs: (projectId, datasetId, token, options = {}) =>
    submitTrainingEndpoint(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/analysis-jobs`, token, options),
  batchDescribeJobs: (projectId, datasetId, token, options = {}) =>
    submitTrainingEndpoint(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/batch-describe-jobs`, token, options),
  // A page of the dataset's describe jobs, newest first (GET), so the dialog can rebuild its table.
  // `unfinished` keeps only jobs still queued or running.
  listBatchDescribeJobs: (projectId, datasetId, token, { offset = 0, limit, unfinished = false } = {}, options = {}) =>
    apiFetch(
      `/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/batch-describe-jobs?offset=${encodeURIComponent(offset)}${limit ? `&limit=${encodeURIComponent(limit)}` : ""}${unfinished ? "&unfinished=true" : ""}`,
      token,
      options,
    ),
  // `model` (a describer repo) selects that model's default instruction and limit.
  defaultDescribePrompt: (token, options = {}, model = "") =>
    apiFetch(`/api/v1/training/describe-prompt/default${model ? `?model=${encodeURIComponent(model)}` : ""}`, token, options),
  // On a list, `model` makes the built-in default preset that model's default instruction.
  describePromptPresets: (token, options = {}, model = "") =>
    apiFetch(`/api/v1/training/describe-prompt/presets${model ? `?model=${encodeURIComponent(model)}` : ""}`, token, options),
  describePromptPreset: (presetId, token, options = {}) =>
    apiFetch(`/api/v1/training/describe-prompt/presets/${encodeURIComponent(presetId)}`, token, options),
  faceAnalysisJobs: (projectId, datasetId, token, options = {}) =>
    submitTrainingEndpoint(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/face-analysis-jobs`, token, options),
  subjectMaskJobs: (projectId, datasetId, token, options = {}) =>
    submitTrainingEndpoint(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/subject-mask-jobs`, token, options),
  subjectMasks: (projectId, datasetId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/subject-masks`, token, options),
  subjectMask: (projectId, datasetId, itemId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/items/${encodeURIComponent(itemId)}/subject-mask`, token, options),
  smartCrop: (projectId, datasetId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/smart-crop`, token, options),
  stripExif: (projectId, datasetId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/strip-exif`, token, options),
  jobs: (projectId, token, options = {}) =>
    submitTrainingEndpoint(`/api/v1/projects/${encodeURIComponent(projectId)}/training/jobs`, token, options),
  savedRuns: (projectId, token, { offset = 0, limit = 25 } = {}, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/runs?offset=${encodeURIComponent(offset)}&limit=${encodeURIComponent(limit)}`, token, options),
  removeSavedRun: (projectId, jobId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/training/runs/${encodeURIComponent(jobId)}`, token, { ...options, method: "DELETE" }),
};
