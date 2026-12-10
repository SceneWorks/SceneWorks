import { BATCH_SUBMISSION_CONCURRENCY, batchItemStatus, recordBatchEnqueueFailure, settlePromptBatchRun, summarizeBatchRun } from "./batchOps.js";
import { createJobSubmissionGroup } from "./createJob.js";
import { terminalStatuses } from "./constants.js";
import { MAX_VALIDATION_BATCH, validatePortableBatch } from "./portableValidation.js";

// The studio-agnostic half of a prompt batch run (SW-7479, extracted from Image Studio's
// imageBatchRuntime.js): one run at a time per studio, its progress, the active-job limit that
// holds the fan-out back, Stop and Cancel remaining, and teardown when the project changes or the
// owner goes away. A studio's runtime decides only what each job is: Image Studio resolves,
// expands and validates its prompts (imageBatchRuntime.js); Video, Character and Simple Image Studio hand over
// requests they already built (`createBatchRuntime` below).
//
// Loaded only with a studio's batch runtime, never with a studio route: useBatchController (in the
// app shell) imports it lazily the first time a batch runs.
//
// This factory receives only the publisher, so an asynchronous run cannot pin a retired React
// render's jobs, catalogs, previews, or component callbacks.
export function createBatchFanOut(setBatchRun) {
  const ref = (current) => ({ current });
  const batchObservedJobsRef = ref(new Map());

  const batchRunRef = ref(null);

  const batchSlotWaitersRef = ref([]);

  const batchOwnerRef = ref(null);

  const batchProjectRef = ref(null);

  const batchJobsRef = ref([]);

  const batchJobActionRef = ref(null);

  // Bulk cancel (`POST /api/v1/jobs/cancel`): one request, one transaction and one queue
  // refresh for a whole batch. Stopping a 42-job batch with one per-job POST each took
  // minutes and starved the browser's connection pool.
  const batchCancelJobsRef = ref(null);

  function cancelBatchJobs(jobs) {
    if (!jobs.length) return;
    if (jobs.length > 1 && batchCancelJobsRef.current) {
      batchCancelJobsRef.current(jobs.map((job) => job.id));
      return;
    }
    for (const job of jobs) batchJobActionRef.current(job, "cancel");
  }

  function replaceBatchRun(next) {
    batchRunRef.current = next;
    setBatchRun(next);
  }

  function releaseBatchSlotWaiters() {
    const waiters = batchSlotWaitersRef.current.splice(0);
    for (const resolve of waiters) resolve();
  }

  async function waitForBatchSlot(owner, activeJobLimit) {
    while (!owner.stopped && !owner.enqueueStopped && batchProjectRef.current === owner.projectId && batchOwnerRef.current === owner) {
      const activeJobIds = batchRunRef.current?.activeJobIds ?? [];
      if (activeJobIds.length + owner.submissions.size < activeJobLimit) return;
      await new Promise((resolve) => batchSlotWaitersRef.current.push(resolve));
    }
  }

  const stopped = (owner) => owner.stopped || batchProjectRef.current !== owner.projectId || batchOwnerRef.current !== owner;

  // Start a run of `total` items: the run this owner reports into, or null when a run is still
  // queueing or no project is open. `origin` names the panel that started it, when several panels
  // share one run (Character Studio), and stays on the run state.
  function begin(total, origin) {
    if (batchRunRef.current?.submitting || !batchProjectRef.current) return null;
    const owner = { stopped: false, enqueueStopped: false, projectId: batchProjectRef.current,
      jobs: new Map(), submissions: new Set(), submissionGroup: createJobSubmissionGroup(), controller: new AbortController() };
    batchOwnerRef.current = owner;
    batchObservedJobsRef.current.clear();
    // Keep scalar totals plus a bounded in-flight id set. Once the set reaches the normal
    // batch cap, wait for a terminal job before posting the next resolved prompt.
    replaceBatchRun({
      submitting: true,
      total,
      submitted: 0,
      completed: 0,
      failed: 0,
      activeJobIds: [],
      ...(origin ? { origin } : {}),
    });
    return owner;
  }

  function stopEnqueue(owner) {
    owner.enqueueStopped = true;
    releaseBatchSlotWaiters();
  }

  // Post one prepared entry, `{ n, request }` (n = the prompts the job carries) or `{ n, error }`,
  // and account for its job id or failure. An entry that went through portable validation carries
  // `portable`; anything but a valid result stops the run.
  async function submitEntry(owner, entry, createJob, fallbackError) {
    const { n, request } = entry;
    try {
      if ("error" in entry) throw entry.error;
      if (stopped(owner)) return;
      if ("portable" in entry) {
        const { portable } = entry;
        if (portable.state !== "valid") {
          const error = new Error(portable.state === "invalid"
            ? portable.refusal.detail
            : "The server must check these options. Reconnect to continue.");
          error.portableStop = true;
          throw error;
        }
      }
      const result = createJob.withResult
        ? await createJob.withResult([request], { shouldContinue: () => !stopped(owner), signal: owner.controller.signal,
            submissionGroup: owner.submissionGroup })
        : { job: await createJob(request) };
      if (result.cancelled) { stopEnqueue(owner); return; }
      const { job } = result;
      const failure = result.error || "Job creation returned no job ID.";
      if (stopped(owner)) {
        if (job?.id) batchJobActionRef.current(job, "cancel");
        if (!owner.disposed && batchOwnerRef.current === owner && batchProjectRef.current === owner.projectId) {
          const current = batchRunRef.current;
          if (current) {
            if (job?.id) {
              owner.jobs.set(job.id, job);
              replaceBatchRun({ ...current, submitted: current.submitted + n,
                activeJobIds: [...current.activeJobIds, job.id], sizes: { ...current.sizes, [job.id]: n } });
            } else {
              replaceBatchRun(recordBatchEnqueueFailure(current, n, failure));
            }
          }
        }
        return;
      }
      if (job?.id) owner.jobs.set(job.id, job);
      const current = batchRunRef.current;
      if (!current) return;
      replaceBatchRun(
        job?.id
          ? {
              ...current,
              submitted: current.submitted + n,
              activeJobIds: [...current.activeJobIds, job.id],
              sizes: { ...current.sizes, [job.id]: n },
            }
          : recordBatchEnqueueFailure(current, n, failure),
      );
      if (result.stop) stopEnqueue(owner);
    } catch (error) {
      if (owner.disposed || batchOwnerRef.current !== owner || batchProjectRef.current !== owner.projectId) return;
      const current = batchRunRef.current;
      if (!current) return;
      replaceBatchRun(recordBatchEnqueueFailure(current, n, error?.message || (typeof error === "string" ? error : fallbackError)));
      if (stopped(owner) || error?.portableStop) stopEnqueue(owner);
    }
  }

  // Feed the run: while `hasMore()`, `prepare()` the next entries and post them, at most
  // `submissionLimit` at a time and never more than `activeJobLimit` jobs in flight. Returns once
  // every post has answered.
  async function drive(owner, { activeJobLimit, submissionLimit = BATCH_SUBMISSION_CONCURRENCY, hasMore, prepare, createJob, fallbackError }) {
    let prepared = [];
    while (!stopped(owner) && !owner.enqueueStopped && (prepared.length || hasMore())) {
      if (owner.submissions.size >= submissionLimit) await Promise.race(owner.submissions);
      await waitForBatchSlot(owner, activeJobLimit);
      if (stopped(owner) || owner.enqueueStopped) break;
      if (!prepared.length) prepared = await prepare();
      if (stopped(owner) || owner.enqueueStopped || !prepared.length) break;
      // A response may have opened recovery while we awaited validation or a queue slot.
      if (owner.submissionGroup.recovery) await owner.submissionGroup.recovery.promise;
      if (stopped(owner) || owner.enqueueStopped) break;
      const submission = submitEntry(owner, prepared.shift(), createJob, fallbackError).finally(() => {
        owner.submissions.delete(submission);
        releaseBatchSlotWaiters();
      });
      owner.submissions.add(submission);
    }
    // A POST already in flight may commit after Stop. Drain every response so its id
    // is accounted for (or cancelled) before releasing this run's submission ownership.
    await Promise.all(owner.submissions);
    const current = batchRunRef.current;
    if (current && !stopped(owner)) replaceBatchRun({ ...current, submitting: false, expanding: null });
    else if (current && !owner.disposed && batchOwnerRef.current === owner && batchProjectRef.current === owner.projectId) replaceBatchRun({ ...current, submitting: false, expanding: null });
  }

  // Stop the enqueue loop (if still running) and cancel every still-pending job in the run;
  // completed/failed items are left as-is.
  function cancelBatchRun() {
    if (batchOwnerRef.current) {
      batchOwnerRef.current.stopped = true;
      batchOwnerRef.current.controller.abort();
    }
    releaseBatchSlotWaiters();
    const current = batchRunRef.current;
    if (!current) {
      return;
    }
    const cancellable = [];
    for (const jobId of current.activeJobIds) {
      const status = batchItemStatus(jobId, batchJobsRef.current, batchObservedJobsRef.current);
      if (status !== "queued" && status !== "running") {
        continue;
      }
      const job = batchJobsRef.current.find((entry) => entry.id === jobId) ?? batchOwnerRef.current?.jobs.get(jobId);
      if (job) {
        cancellable.push(job);
      }
    }
    cancelBatchJobs(cancellable);
  }

  function observeJobs(jobs) {
    const current = batchRunRef.current;
    if (!current) return;
    const batchJobIds = new Set(current.activeJobIds);
    for (const job of jobs) {
      if (batchJobIds.has(job.id)) {
        const status =
          job.status === "completed"
            ? "completed"
            : terminalStatuses.has(job.status)
              ? "failed"
              : "observed";
        batchObservedJobsRef.current.set(job.id, status);
      }
    }
    const settled = settlePromptBatchRun(current, jobs, batchObservedJobsRef.current);
    if (settled !== current) {
      for (const id of current.activeJobIds) {
        if (!settled.activeJobIds.includes(id)) batchOwnerRef.current?.jobs.delete(id);
      }
      batchRunRef.current = settled;
      setBatchRun(settled);
      releaseBatchSlotWaiters();
    }
  }
  return {
    begin, stopped, drive, current: () => batchRunRef.current,
    replaceBatchRun, cancelBatchRun, observeJobs,
    progress: (jobs) => batchRunRef.current
      ? summarizeBatchRun(batchRunRef.current, jobs, batchObservedJobsRef.current) : null,
    commit(projectId, jobs, jobAction, cancelJobs = null) {
      batchProjectRef.current = projectId;
      batchJobsRef.current = jobs;
      batchJobActionRef.current = jobAction;
      batchCancelJobsRef.current = cancelJobs;
    },
    attachProject() {
      if (batchOwnerRef.current && batchOwnerRef.current.projectId !== batchProjectRef.current) {
        batchOwnerRef.current = null;
        batchObservedJobsRef.current.clear();
        replaceBatchRun(null);
      }
    },
    dispose() {
      const owner = batchOwnerRef.current;
      if (!owner) return;
      owner.stopped = true;
      owner.controller.abort();
      owner.disposed = true;
      releaseBatchSlotWaiters();
      const cancellable = [];
      for (const [id, submittedJob] of owner.jobs) {
        const job = batchJobsRef.current.find((entry) => entry.id === id) ?? submittedJob;
        if (job && !terminalStatuses.has(job.status)) cancellable.push(job);
      }
      cancelBatchJobs(cancellable);
    },
  };
}

// The batch runtime Video Studio and Character Studio load (useBatchController's `createBatchRuntime`):
// one job per request, posted in list order. The studio builds every request from its current
// settings before the run starts, so the run holds plain request data and the job creator only.
// `fallbackError` names a failed post that gave no reason.
export function createBatchRuntime(setBatchRun) {
  const fanOut = createBatchFanOut(setBatchRun);
  async function runBatch({
    BATCH_ACTIVE_JOB_LIMIT, requests, createJob, fallbackError = "Could not enqueue the job.", origin, kind, token = "",
  }) {
    const owner = fanOut.begin(requests.length, origin);
    if (!owner) return;
    let next = 0;
    // Each request is checked by the option check (`kind`) exactly as it is sent, a window at a
    // time, as Image Studio's batch does (imageBatchRuntime.js): a refused request fails with its
    // reason and stops the rest.
    async function prepare() {
      const window = requests.slice(next, next + MAX_VALIDATION_BATCH).map((request) => ({ n: 1, request }));
      next += window.length;
      if (!kind) return window;
      try {
        const results = await validatePortableBatch({
          kind, requests: window.map(({ request }) => ({ ...request, projectId: owner.projectId })),
          token, signal: owner.controller.signal,
        });
        window.forEach((entry, index) => { entry.portable = results[index]; });
      } catch (cause) {
        const error = new Error(cause?.message || "Could not check these jobs.");
        error.portableStop = true;
        window.forEach((entry) => { entry.error = error; });
      }
      return fanOut.stopped(owner) ? [] : window;
    }
    await fanOut.drive(owner, {
      activeJobLimit: BATCH_ACTIVE_JOB_LIMIT,
      hasMore: () => next < requests.length,
      prepare,
      createJob,
      fallbackError,
    });
  }
  return { ...fanOut, runBatch };
}
