import { iterateBatch, parsePromptResolution, largestResolutionForRatio } from "../../promptBatch.js";
import { BATCH_SUBMISSION_CONCURRENCY, recordBatchEnqueueFailure } from "../../batchOps.js";
import { createBatchFanOut } from "../../batchFanOut.js";
import { serializeCaption, validateCaption } from "../../ideogramCaption.js";
import { PROMPT_REFINE_MODEL_ID } from "../../constants.js";
import { MAX_VALIDATION_BATCH, validatePortableBatch } from "../../portableValidation.js";
import { resolveDatasetBatchSource } from "./datasetBatch.js";

// Keep batching rules with the background runtime. Importing screen-only sampling
// controls here makes the lazy runtime fetch the entire Image Studio route.
// Prompts per native prompt-batch job (sc-25681, `image.maxPromptBatchImages`): 1 = one job each.
export const promptBatchSize = (model, count) =>
  Math.max(1, Math.floor((model?.image?.maxPromptBatchImages || 1) / Math.max(1, count)));

// Dataset sources are looked up a few at a time per validation window, so a large dataset
// neither serializes on round trips nor starves the browser's connection pool.
export const DATASET_SOURCE_CONCURRENCY = 4;

// This factory receives only the publisher, so an asynchronous run cannot pin
// a retired React render's jobs, catalogs, previews, or component callbacks. The run itself
// (progress, the active-job limit, Stop, Cancel remaining and teardown) is the shared fan-out
// (batchFanOut.js, SW-7479); this runtime decides what each image job is.
export function createImageBatchRuntime(setBatchRun) {
  const fanOut = createBatchFanOut(setBatchRun);
  const { replaceBatchRun } = fanOut;

  // Expand every resolved prompt with MiniMax-H3-Image's expander, one job after another. A
  // prompt whose expansion fails is recorded as a failed batch item (with the reason) and not
  // rendered; Stop ends the phase and queues nothing. Returns the items to render.
  async function expandBatchItems(entries, owner, stopped, batchExpansion) {
    const { expandPrompt, copy, modelId, referenceAssetIds, useSizes, proposedResolution, failureMessage } = batchExpansion;
    const ready = [];
    const progress = (done) => {
      const current = fanOut.current();
      if (current) replaceBatchRun({ ...current, expanding: { done, total: entries.length } });
    };
    progress(0);
    for (let index = 0; index < entries.length; index += 1) {
      if (stopped()) return [];
      const item = entries[index];
      if (!item.prompt.trim()) {
        ready.push(item);
        progress(index + 1);
        continue;
      }
      try {
        const result = await expandPrompt({
          prompt: item.prompt.trim(),
          modelId,
          projectId: owner.projectId,
          sourceAssetIds: referenceAssetIds,
          signal: owner.controller.signal,
        });
        if (stopped()) return [];
        const expanded = String(result?.refinedPrompt ?? "").trim();
        if (!expanded) throw new Error("The prompt expander returned an empty prompt.");
        // The proposed size is opt-in, and a prompt's own [size] always wins.
        const size = useSizes && !item.resolution ? /^(\d+)x(\d+)$/.exec(proposedResolution(result?.rewriteSuggestion) || "") : null;
        ready.push({
          prompt: expanded,
          resolution: size ? { width: Number(size[1]), height: Number(size[2]) } : item.resolution,
          negativePrompt: item.negativePrompt,
        });
      } catch (error) {
        if (stopped() || error?.name === "AbortError") return [];
        const current = fanOut.current();
        if (!current) return [];
        replaceBatchRun(recordBatchEnqueueFailure(current, 1, copy.batch.failed(index + 1, failureMessage(error))));
      }
      progress(index + 1);
    }
    const current = fanOut.current();
    if (current) replaceBatchRun({ ...current, expanding: null });
    return ready;
  }

  // Fan out one image job per resolved prompt (mirrors the asset batch, sc-6112): each
  // posts independently so the worker runs them serially with its between-image cache
  // release, and progress/cancel read the live jobs feed.
  async function runBatch({
    BATCH_ACTIVE_JOB_LIMIT, batchPrompts, batchVariables, resolutionOptions, sizeEnvelope = null, batchMegapixels,
    structuredPromptModel, batchJobCount, selectedModel, token = "",
    buildBatchJobRequest, onMagicExpand, batchExpansion = null, createImageJob,
    datasetBatch = null, batchNegativePrompts = {},
  }) {
    const owner = fanOut.begin(batchJobCount);
    if (!owner) return;
    const stopped = () => fanOut.stopped(owner);
    // sc-25681: a model with a native prompt batch (Iris-3B) packs consecutive same-size prompts
    // into one job of up to `promptBatchSize` prompts; every other model keeps one job per prompt.
    // The job's own `count` (a preset stack may override the studio's), so prompts × count fits.
    const size = datasetBatch ? 1 : promptBatchSize(selectedModel, buildBatchJobRequest("").count);
    function* resolvedItems() {
      if (datasetBatch) {
        for (const item of datasetBatch.items) yield { prompt: datasetBatch.prompt, item };
        return;
      }
      for (const entry of iterateBatch(batchPrompts, batchVariables)) {
        // Strip a leading [WxH] directive (sc-10063): the model gets the clean prompt, the job
        // gets that per-prompt resolution. A Batch Roulette line carries its own negative phrases
        // (SW-7483), added to the studio's negative prompt for that job only.
        yield { ...parsePromptResolution(entry.prompt, resolutionOptions, sizeEnvelope, batchMegapixels), negativePrompt: batchNegativePrompts?.[entry.prompt] ?? "" };
      }
    }
    // Prompt expansion runs to the end BEFORE the first image job is queued, so the expander and
    // the image model each load once rather than alternating per prompt.
    const items = batchExpansion && !datasetBatch ? await expandBatchItems([...resolvedItems()], owner, stopped, batchExpansion) : resolvedItems();
    function* chunks() {
      let chunk = [];
      for (const item of items) {
        // One native prompt-batch job has one size and one negative prompt.
        if (chunk.length >= size || (chunk[0] && (JSON.stringify(chunk[0].resolution) !== JSON.stringify(item.resolution)
          || (chunk[0].negativePrompt ?? "") !== (item.negativePrompt ?? "")))) {
          yield chunk;
          chunk = [];
        }
        chunk.push(item);
      }
      if (chunk.length) yield chunk;
    }
    const chunkIterator = chunks();
    let nextChunk = chunkIterator.next();
    // All direct-prompt models share bounded validation windows. Keep structured-caption
    // refinement just-in-time, so stopping or a refusal never rewrites later prompts. A dataset
    // batch shares one caption, so once it exists its windows are as wide as a direct prompt's.
    let datasetCaption;
    async function resolveDatasetSources(chunks) {
      const results = new Array(chunks.length);
      let next = 0;
      async function resolveNext() {
        while (next < chunks.length && !stopped()) {
          const index = next;
          next += 1;
          try {
            results[index] = { source: await resolveDatasetBatchSource({
              projectId: owner.projectId, datasetId: datasetBatch.datasetId, item: chunks[index][0].item,
              token, signal: owner.controller.signal,
            }) };
          } catch (error) {
            results[index] = { error };
          }
        }
      }
      await Promise.all(Array.from({ length: Math.min(DATASET_SOURCE_CONCURRENCY, chunks.length) }, resolveNext));
      return results;
    }
    async function prepareValidationBatch() {
      const prepared = [];
      const limit = structuredPromptModel && !(datasetBatch && datasetCaption) ? 1 : MAX_VALIDATION_BATCH;
      const window = [];
      while (window.length < limit && !nextChunk.done) {
        window.push(nextChunk.value);
        nextChunk = chunkIterator.next();
      }
      const sources = datasetBatch && window.length ? await resolveDatasetSources(window) : null;
      if (stopped()) return [];
      for (const [index, chunk] of window.entries()) {
        if (stopped()) return [];
        const [{ prompt: cleanPrompt, resolution: promptResolution, negativePrompt }] = chunk;
        let resolution = promptResolution;
        const entry = { n: chunk.length };
        prepared.push(entry);
        try {
          let editSourceAssetId;
          if (datasetBatch) {
            if (sources[index].error) throw sources[index].error;
            const { source } = sources[index];
            editSourceAssetId = source.id;
            // The server measures the dataset's saved file, including crops, instead of
            // trusting the original Library asset. The job edits that file where it lives.
            resolution = largestResolutionForRatio(Number(source.file?.width), Number(source.file?.height), resolutionOptions);
            if (!resolution) throw new Error("Could not choose an output size from the dataset image's dimensions and the model's supported resolutions.");
          }
          if (structuredPromptModel) {
            // Structured-caption models need a JSON caption before validation (sc-9980).
            // A prompt that fails to expand fails only that item; the rest continue.
            const expanded = datasetCaption ?? await onMagicExpand(cleanPrompt);
            if (stopped()) return [];
            if (!validateCaption(expanded).ok) {
              throw new Error("Auto-generated caption was invalid.");
            }
            if (datasetBatch) datasetCaption = expanded;
            entry.request = buildBatchJobRequest(cleanPrompt, {
              promptToSend: serializeCaption(expanded),
              sendStructured: true,
              submitCaption: expanded,
              submitBackend: PROMPT_REFINE_MODEL_ID,
              resolution,
              editSourceAssetId,
              negativePrompt,
            });
          } else {
            entry.request = buildBatchJobRequest(cleanPrompt, { resolution, editSourceAssetId, negativePrompt, appearancePromptBatch: entry.n > 1 ? chunk.map((item) => item.prompt) : undefined });
            // Each prompt composed exactly as its own job would be; `prompt` stays prompts[0].
            if (entry.n > 1) {
              const requests = chunk.map((item) => buildBatchJobRequest(item.prompt, { resolution, negativePrompt }));
              entry.request.prompts = requests.map((item) => item.prompt);
            }
          }
        } catch (error) {
          entry.error = error;
        }
      }
      const ready = prepared.filter((entry) => !("error" in entry));
      if (ready.length && !stopped()) {
        try {
          const results = await validatePortableBatch({
            kind: "image", requests: ready.map(({ request }) => ({ ...request, projectId: owner.projectId })),
            token, signal: owner.controller.signal,
          });
          ready.forEach((entry, index) => { entry.portable = results[index]; });
        } catch (cause) {
          const error = new Error(cause?.message || "Could not validate image jobs.");
          error.portableStop = true;
          ready.forEach((entry) => { entry.error = error; });
        }
      }
      return prepared;
    }
    // Dataset edits queue like prompt jobs: every image is submitted up front (bounded only by
    // the active-job cap) so the scheduler can spread them across workers and GPUs.
    await fanOut.drive(owner, {
      activeJobLimit: BATCH_ACTIVE_JOB_LIMIT,
      submissionLimit: structuredPromptModel ? 1 : BATCH_SUBMISSION_CONCURRENCY,
      hasMore: () => !nextChunk.done,
      prepare: prepareValidationBatch,
      createJob: createImageJob,
      fallbackError: "Could not enqueue image job.",
    });
  }

  return {
    runBatch,
    replaceBatchRun,
    cancelBatchRun: fanOut.cancelBatchRun,
    observeJobs: fanOut.observeJobs,
    progress: fanOut.progress,
    commit: fanOut.commit,
    attachProject: fanOut.attachProject,
    dispose: fanOut.dispose,
  };
}

// The factory useBatchController loads from a studio's runtime module.
export { createImageBatchRuntime as createBatchRuntime };
