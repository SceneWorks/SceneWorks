import { useAppDomainValue } from "../context/useAppDomainValue.js";
import { jobsApi } from "../api/jobsResources.js";
import { notifyJobSubmitWarning } from "../api/jobs.js";
import { useCallback, useMemo } from "react";
import { CREATE_JOB_DEFINITIONS, makeCreateJob } from "../createJob.js";
import { refModsApi } from "../api/refModsResources.js";
import { upsertJobNewest } from "../sorters.js";

// F-189: extracted from App along its existing concern boundary.
export function useJobCreators({
  token, activeProject, requestedGpu, setJobs, setError, onWarning, setActiveView, activeViewRef, confirmWorkflowEmbeddingBeforeGeneration
}) {
  // sc-4194: defined here (above the data hooks) because useTimelines takes it as a
  // dependency; a stable identity keeps the timeline hook's queue action stable too.
  const createVideoJob = useMemo(
    () =>
      makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.video,
        token,
        project: activeProject,
        requestedGpu,
        setJobs,
        setError,
        onWarning,
        afterCreate: (_job, _payload, { navigateToQueue = false } = {}) => {
          if (navigateToQueue) {
            setActiveView("Queue");
          }
        },
      }),
    [token, activeProject, requestedGpu, setJobs, setError, onWarning, setActiveView],
  );

  // SceneWorks Audio Studio (epic 13400 / sc-13404): the audio analogue of createVideoJob. POSTs to
  // the typed /api/v1/audio/jobs endpoint, which resolves + injects the model's manifest entry and
  // enqueues an `audio_generate` job the worker routes to the candle audio lane. `payload` carries
  // { modelId → model, prompt, voice, language, targetDurationSecs, seed }.
  const createAudioJob = useMemo(
    () =>
      makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.audio,
        token,
        project: activeProject,
        requestedGpu,
        setJobs,
        setError,
        onWarning,
      }),
    [token, activeProject, requestedGpu, setJobs, setError, onWarning],
  );

  const createPlaceholderJob = useCallback(
    async (event, prompt) => {
      event.preventDefault();
      try {
        const job = await jobsApi.list(token, {
          method: "POST",
          body: JSON.stringify({
            type: "placeholder",
            projectId: activeProject?.id ?? null,
            projectName: activeProject?.name ?? null,
            requestedGpu,
            payload: {
              prompt,
              createdFrom: activeViewRef.current,
            },
          }),
        });
        const warned = notifyJobSubmitWarning(job);
        if (warned) onWarning?.(warned.text, job);
        setActiveView("Queue");
        setError("");
      } catch (err) {
        setError(err.message);
      }
    },
    [token, activeProject?.id, activeProject?.name, requestedGpu, activeViewRef, setActiveView, setError, onWarning],
  );

  const createImageJob = useMemo(
    () =>
      makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.image,
        token,
        project: activeProject,
        requestedGpu,
        setJobs,
        setError,
        onWarning,
        // Every image-producing studio shares this preflight. The first undecided request waits
        // here, before the POST, until the recipe-sharing choice is durably saved.
        beforeCreate: confirmWorkflowEmbeddingBeforeGeneration,
      }),
    [token, activeProject, requestedGpu, setJobs, setError, onWarning, confirmWorkflowEmbeddingBeforeGeneration],
  );

  const createVectorJob = useMemo(
    () => makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.vector, token, project: activeProject, requestedGpu, setJobs, setError, onWarning }),
    [token, activeProject, requestedGpu, setJobs, setError, onWarning],
  );

  const createVectorPromptWorkflow = useMemo(
    () => makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.vectorPrompt, token, project: activeProject, requestedGpu, setJobs, setError, onWarning }),
    [token, activeProject, requestedGpu, setJobs, setError, onWarning],
  );

  // Standalone video upscale (epic 4811 / sc-4816): the net-new `video_upscale` job runs
  // on the generic /api/v1/jobs endpoint (like image_upscale), not the generation video
  // endpoint. `payload` carries { sourceAssetId, factor, engine, softness, model, displayName }.
  const createVideoUpscaleJob = useMemo(
    () =>
      makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.videoUpscale,
        token,
        project: activeProject,
        requestedGpu,
        setJobs,
        setError,
        onWarning,
      }),
    [token, activeProject, requestedGpu, setJobs, setError, onWarning],
  );

  const createVqaJob = useMemo(
    () =>
      makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.vqa,
        token,
        project: activeProject,
        requestedGpu,
        setJobs,
        setError,
        onWarning,
      }),
    [token, activeProject, requestedGpu, setJobs, setError, onWarning],
  );

  const createInterleaveJob = useMemo(
    () =>
      makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.interleave,
        token,
        project: activeProject,
        requestedGpu,
        setJobs,
        setError,
        onWarning,
      }),
    [token, activeProject, requestedGpu, setJobs, setError, onWarning],
  );
  // MiniMax-H3 RefMod creation (SW-6056, SW-6057): queues a `ref_mod_create` job for the ordered
  // inputs (assets, datasets, folders), optional masks, load caps and the full recipe. The job joins
  // the shared feed immediately, so progress, cancel, retry and restart recovery are the ordinary
  // job infrastructure's. Rejections propagate so the form shows them.
  // SW-6058: `scope: "project"` saves the RefMod to this project's library; the project is the one
  // the route names.
  const createRefModJob = useCallback(
    async ({ inputs, mask, load, recipe, scope }) => {
      const body = { inputs, load, recipe, requestedGpu };
      if (mask) body.mask = mask;
      if (scope) body.scope = scope;
      const job = await refModsApi.createJob(activeProject?.id, token, {
        method: "POST",
        body: JSON.stringify(body),
      });
      const warned = notifyJobSubmitWarning(job);
      if (warned) onWarning?.(warned.text, job);
      setJobs((items) => upsertJobNewest(items, job));
      return job;
    },
    [token, activeProject?.id, requestedGpu, setJobs, onWarning],
  );
  // SW-6061: one `ref_mod_batch_create` job for several training datasets (one RefMod each).
  const createRefModBatchJob = useCallback(
    async (body) => {
      const job = await refModsApi.createBatchJob(activeProject?.id, token, {
        method: "POST",
        body: JSON.stringify({ ...body, requestedGpu }),
      });
      const warned = notifyJobSubmitWarning(job);
      if (warned) onWarning?.(warned.text, job);
      setJobs((items) => upsertJobNewest(items, job));
      return job;
    },
    [token, activeProject?.id, requestedGpu, setJobs, onWarning],
  );
  const context = useAppDomainValue({
    createRefModJob,
    createRefModBatchJob,
    createVideoJob,
    createAudioJob,
    createPlaceholderJob,
    createImageJob,
    createVectorJob,
    createVectorPromptWorkflow,
    createVideoUpscaleJob,
    createVqaJob,
    createInterleaveJob
  });
  return { ...context, context };
}
