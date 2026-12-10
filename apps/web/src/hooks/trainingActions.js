import { trainingApi } from "../api/trainingResources.js";
import { rethrowUnlessPrompted } from "../modelLibrary.js";
import { upsertJobNewest } from "../sorters.js";

// The training-dataset and training-job actions behind `useTraining`. Each runs when the user
// works in the Training screens or the Library's add-to-dataset action, so this module loads on
// the first one instead of with the app shell. Each takes the hook's
// `{ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets, setJobs, setError }`
// and the action's arguments, and resolves or rejects exactly as the action did.

export async function loadTrainingDataset({ token, activeProject }, datasetId, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    return null;
  }
  return trainingApi.dataset(projectId, datasetId, token);
}

// Dataset Doctor readiness report (sc-6533/6534). A read over the SAVED dataset
// — pixel metrics (blur/dup/exposure) need the files on disk — so callers fetch
// it keyed on the dataset version, not the live unsaved selection. `query` is the
// pre-built query string (target resolution / kind / min) from readinessQueryParams;
// `signal` lets a stale fetch be aborted when the target or dataset changes.
export async function loadTrainingDatasetReadiness({ token, activeProject }, datasetId, query = "", projectId = activeProject?.id, { signal } = {}) {
  if (!projectId || !datasetId) {
    return null;
  }
  const suffix = query ? `?${query}` : "";
  return trainingApi.readiness(projectId, datasetId, suffix, token, { signal });
}

// How far the running readiness check has got ({ checked, total }, both 0 when idle). The first
// check of a large dataset decodes every image, so the Doctor shows this while it waits.
export async function loadTrainingDatasetReadinessProgress({ token, activeProject }, datasetId, projectId = activeProject?.id, { signal } = {}) {
  if (!projectId || !datasetId) {
    return null;
  }
  return trainingApi.readinessProgress(projectId, datasetId, token, { signal });
}

// Persist (or clear) a per-image quality override (sc-6534). `checks` is the full set of dismissed
// findings for the item (the endpoint replaces the stored set); an empty array clears it. A
// metadata write — it does not bump the dataset version — so callers refetch readiness, not the
// dataset, afterward.
export async function setTrainingDatasetItemQualityAck({ token, activeProject }, datasetId, itemId, checks, options = {}) {
  // sc-8942 (F-140): single options object. The optional target project is a named
  // `projectId` field (defaulting to the active project) rather than the old
  // type-switching 4th param (string=projectId | object=options), which was unique in
  // the codebase and easy to call wrong — a mistyped arg silently fell through to the
  // active project. No caller ever used the string form, so this is behavior-preserving.
  const { projectId = activeProject?.id, expectedContentHash, expectedCaptionHash } = options ?? {};
  if (!projectId || !datasetId || !itemId) {
    throw new Error("Select a training dataset item first.");
  }
  const body = {
    checks,
    ...(expectedContentHash ? { expectedContentHash } : {}),
    ...(expectedCaptionHash ? { expectedCaptionHash } : {}),
  };
  return trainingApi.qualityAck(projectId, datasetId, itemId, token, { method: "POST", body: JSON.stringify(body) });
}

export async function createTrainingDataset({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, payload, projectId = activeProject?.id) {
  if (!projectId) {
    throw new Error("Create or open a project first.");
  }
  const created = await trainingApi.datasets(projectId, token, {
    method: "POST",
    body: JSON.stringify(payload),
  });
  if (isCurrentTrainingRequest(projectId)) {
    await refreshTrainingDatasets(projectId);
  }
  return created;
}

export async function uploadTrainingDatasetItem({ token, activeProject }, file, projectId = activeProject?.id, { signal } = {}) {
  if (!projectId) {
    throw new Error("Create or open a project first.");
  }
  const form = new FormData();
  form.append("file", file);
  return trainingApi.uploads(projectId, token, {
    method: "POST",
    body: form,
    signal,
  });
}

export async function uploadLtxPreparedBundle({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, datasetId, itemId, file, projectId = activeProject?.id) {
  if (!projectId || !datasetId || !itemId) {
    throw new Error("Save the dataset before uploading an LTX prepared bundle.");
  }
  const form = new FormData();
  form.append("file", file);
  const updated = await trainingApi.ltxPreparedBundle(projectId, datasetId, itemId, token, { method: "POST", body: form });
  if (isCurrentTrainingRequest(projectId)) {
    await refreshTrainingDatasets(projectId);
  }
  return updated;
}

// SW-7468: detach an item's LTX prepared bundle (the API deletes the uploaded file) and refresh.
export async function removeLtxPreparedBundle({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, datasetId, itemId, projectId = activeProject?.id) {
  if (!projectId || !datasetId || !itemId) {
    throw new Error("Save the dataset before removing an LTX prepared bundle.");
  }
  const updated = await trainingApi.ltxPreparedBundle(projectId, datasetId, itemId, token, { method: "DELETE" });
  if (isCurrentTrainingRequest(projectId)) {
    await refreshTrainingDatasets(projectId);
  }
  return updated;
}

export async function updateTrainingDataset({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, datasetId, payload, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const updated = await trainingApi.dataset(projectId, datasetId, token, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
  if (isCurrentTrainingRequest(projectId)) {
    await refreshTrainingDatasets(projectId);
  }
  return updated;
}

// Add library assets after a dataset's current items (the Asset Library's "add to dataset"
// action). Resolves { dataset, addedItemIds, skippedAssetIds }; assets the dataset already holds
// are skipped by the server rather than added twice.
export async function appendTrainingDatasetItems({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, datasetId, assetIds, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const result = await trainingApi.appendItems(projectId, datasetId, token, {
    method: "POST",
    body: JSON.stringify({ items: assetIds.map((assetId) => ({ assetId })) }),
  });
  if (isCurrentTrainingRequest(projectId)) {
    await refreshTrainingDatasets(projectId);
  }
  return result;
}

export async function batchRenameTrainingDataset({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, datasetId, payload, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const updated = await trainingApi.batchRename(projectId, datasetId, token, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  if (isCurrentTrainingRequest(projectId)) {
    await refreshTrainingDatasets(projectId);
  }
  return updated;
}

// Permanently delete a dataset: the DELETE endpoint removes the on-disk dataset root
// (images, caption sidecars, embedding/face sidecars, manifest) AND the SQLite index
// row in one cascade. Like create/update, refresh the list afterward so the removed
// dataset drops out of the picker.
export async function moveTrainingDataset({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, datasetId, destinationProjectId, expectedVersion, projectId = activeProject?.id) {
  if (!projectId || !datasetId || !destinationProjectId || destinationProjectId === projectId) {
    throw new Error("Choose another workspace for this dataset.");
  }
  const result = await trainingApi.moveDataset(projectId, datasetId, token, {
    method: "POST",
    body: JSON.stringify({ destinationProjectId, expectedVersion }),
  });
  if (isCurrentTrainingRequest(projectId)) await refreshTrainingDatasets(projectId);
  return result;
}

export async function deleteTrainingDataset({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, datasetId, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const result = await trainingApi.dataset(projectId, datasetId, token, { method: "DELETE" });
  if (isCurrentTrainingRequest(projectId)) {
    await refreshTrainingDatasets(projectId);
  }
  return result;
}

export async function writeTrainingDatasetCaptionSidecars({ token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets }, datasetId, payload, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const result = await trainingApi.captionSidecars(projectId, datasetId, token, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  if (isCurrentTrainingRequest(projectId)) {
    await refreshTrainingDatasets(projectId);
  }
  return result;
}

export async function createTrainingDatasetCaptionJob({ token, activeProject, setJobs, setError }, datasetId, payload, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const job = await trainingApi.captionJobs(projectId, datasetId, token, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  setJobs((items) => upsertJobNewest(items, job));
  setError("");
  return job;
}

export async function createTrainingDatasetParquetImportJob({ token, activeProject, setJobs, setError }, datasetId, payload, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select an empty training dataset first.");
  }
  const job = await trainingApi.parquetImportJobs(projectId, datasetId, token, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  setJobs((items) => upsertJobNewest(items, job));
  setError("");
  return job;
}

// sc-6539: enqueue a Real-ESRGAN upscale over the low-resolution-flagged dataset items.
export async function createTrainingDatasetUpscaleJob({ token, activeProject, setJobs, setError }, datasetId, payload, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const job = await trainingApi.upscaleJobs(projectId, datasetId, token, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  setJobs((items) => upsertJobNewest(items, job));
  setError("");
  return job;
}

// sc-6535: enqueue the CLIP embedding pass over the dataset. It produces the embedding sidecar the
// readiness fold reads for the Variety / aesthetic / off-style-outlier / caption-alignment checks
// (every kind). Async (GPU); the readiness updates when it finishes.
export async function createTrainingDatasetAnalysisJob({ token, activeProject, setJobs, setError }, datasetId, payload = {}, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const job = await trainingApi.analysisJobs(projectId, datasetId, token, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  setJobs((items) => upsertJobNewest(items, job));
  setError("");
  return job;
}

// sc-6538: enqueue the SCRFD+ArcFace face pass over the dataset. It produces the face sidecar the
// readiness fold reads for the Person identity / no-face / small-subject checks. Async (GPU); the
// readiness updates when it finishes, like the CLIP analysis pass.
export async function createTrainingDatasetFaceAnalysisJob({ token, activeProject, setJobs, setError }, datasetId, payload = {}, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const job = await trainingApi.faceAnalysisJobs(projectId, datasetId, token, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  setJobs((items) => upsertJobNewest(items, job));
  setError("");
  return job;
}

// sc-2126: enqueue SAM3 subject-mask generation over the dataset (one mask per image, consumed by
// the masked-loss trainer). Async (GPU); the mask report refreshes when the job completes.
export async function createTrainingDatasetSubjectMaskJob({ token, activeProject, setJobs, setError }, datasetId, payload = {}, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const job = await trainingApi.subjectMaskJobs(projectId, datasetId, token, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  setJobs((items) => upsertJobNewest(items, job));
  setError("");
  return job;
}

// sc-2126: the dataset's subject-mask coverage + per-image mask status (path, empty, source).
export async function loadTrainingDatasetSubjectMasks({ token, activeProject }, datasetId, projectId = activeProject?.id, { signal } = {}) {
  if (!projectId || !datasetId) {
    return null;
  }
  return trainingApi.subjectMasks(projectId, datasetId, token, { signal });
}

// sc-2126: replace one image's subject mask with an uploaded file. Returns the updated report.
export async function uploadTrainingDatasetSubjectMask({ token, activeProject }, datasetId, itemId, file, projectId = activeProject?.id) {
  if (!projectId || !datasetId || !itemId) {
    throw new Error("Save the dataset before uploading a subject mask.");
  }
  const form = new FormData();
  form.append("file", file);
  return trainingApi.subjectMask(projectId, datasetId, itemId, token, { method: "POST", body: form });
}

// SW-7468: remove one image's subject mask, generated or uploaded. Returns the updated report.
export async function removeTrainingDatasetSubjectMask({ token, activeProject }, datasetId, itemId, projectId = activeProject?.id) {
  if (!projectId || !datasetId || !itemId) {
    throw new Error("Save the dataset before removing a subject mask.");
  }
  return trainingApi.subjectMask(projectId, datasetId, itemId, token, { method: "DELETE" });
}

// sc-6539 synchronous one-tap fixes: POST returns { dataset, applied } for immediate refresh.
export async function smartCropTrainingDataset({ token, activeProject, setError }, datasetId, itemIds, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const result = await trainingApi.smartCrop(projectId, datasetId, token, { method: "POST", body: JSON.stringify({ itemIds }) });
  setError("");
  return result;
}

export async function stripExifTrainingDataset({ token, activeProject, setError }, datasetId, itemIds, projectId = activeProject?.id) {
  if (!projectId || !datasetId) {
    throw new Error("Select a training dataset first.");
  }
  const result = await trainingApi.stripExif(projectId, datasetId, token, { method: "POST", body: JSON.stringify(itemIds ? { itemIds } : {}) });
  setError("");
  return result;
}

export async function createTrainingJob(deps, request, projectId = deps.activeProject?.id) {
  const { token, setJobs, setError } = deps;
  if (!projectId) {
    throw new Error("Select a workspace before creating a training job.");
  }
  let job;
  try {
    job = await trainingApi.jobs(projectId, token, {
      method: "POST",
      body: JSON.stringify(request),
    });
  } catch (error) {
    // A base model on a disconnected library is recoverable, not a failure to print: hand the
    // prompt this exact submission to resume (sc-19709). It owns single-fire, so a reconnect
    // cannot queue two training runs.
    rethrowUnlessPrompted(error, () => createTrainingJob(deps, request, projectId));
  }
  setJobs((items) => upsertJobNewest(items, job));
  setError("");
  return job;
}
