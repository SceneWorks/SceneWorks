import { submitJobRequest } from "./api/jobs.js";
import { jobsApi } from "./api/jobsResources.js";

import { errorStatuses } from "./jobTypes.js";
import { observeJobProgress } from "./jobProgressEvents.js";
import { isPageJobSummary } from "./pageJobState.js";

// Resolve after `ms`, or reject with an AbortError if `signal` fires (or is already
// aborted). Shared by the poll-to-completion runners so a caller's AbortController
// cancels the in-flight 1s wait immediately rather than after the timer elapses.
export function abortableDelay(ms, signal) {
  if (signal?.aborted) {
    return Promise.reject(new DOMException("Aborted", "AbortError"));
  }
  return new Promise((resolve, reject) => {
    const cleanup = () => signal?.removeEventListener("abort", onAbort);
    const timer = window.setTimeout(() => {
      cleanup();
      resolve();
    }, ms);
    function onAbort() {
      window.clearTimeout(timer);
      cleanup();
      reject(new DOMException("Aborted", "AbortError"));
    }
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function runWithJobDeadline(run, signal, deadlineMs, timeoutError) {
  const controller = new AbortController();
  const requestSignal = controller.signal;
  const abortFromCaller = () => controller.abort(signal.reason);
  let rejectOnAbort;
  const aborted = new Promise((_, reject) => {
    rejectOnAbort = () => reject(requestSignal.reason);
    requestSignal.addEventListener("abort", rejectOnAbort, { once: true });
  });
  signal?.addEventListener("abort", abortFromCaller, { once: true });
  let timer;
  const restartDeadline = () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => controller.abort(new Error(timeoutError)), deadlineMs);
  };
  restartDeadline();
  try {
    return await Promise.race([aborted, run(requestSignal, restartDeadline)]);
  } finally {
    window.clearTimeout(timer);
    requestSignal.removeEventListener("abort", rejectOnAbort);
    signal?.removeEventListener("abort", abortFromCaller);
  }
}

// What a worker reports as it works. A heartbeat alone changes none of these, so a worker that is
// alive but stuck still runs out its deadline.
const reportedProgress = (job) => JSON.stringify([job.status, job.stage, job.progress, job.message]);

const cancelRequestSignal = () => AbortSignal.timeout(10_000);

// Shared POST-a-job-then-poll runner (sc-8856). The legacy callers time the polling
// phase. A caller that owns cancellation (`cancelOnExit`) gets one deadline for creation and every
// poll, and the job is canceled when the caller gives up, so it does not keep the GPU from a retry.
// `restartDeadlineOnProgress` (with `cancelOnExit`) makes `deadlineMs` the longest time the job may
// go WITHOUT progress, for work whose total length depends on the model, the tier and the host.
export async function pollJobToCompletion({
  createPath,
  body,
  deadlineMs,
  resolveResult,
  signal,
  token,
  startError,
  failureError,
  timeoutError,
  cancelOnExit = false,
  restartDeadlineOnProgress = false,
  cancelBeforeReceipt,
}) {
  signal?.throwIfAborted();
  let jobId;
  let terminal = false;
  let cancelSent = false;
  function cancelKnownJob() {
    if (!jobId || terminal || cancelSent) return;
    cancelSent = true;
    jobsApi.cancel(jobId, token, { method: "POST", signal: cancelRequestSignal() }).catch(() => {});
  }

  async function pollUntilEvent(updates, requestSignal) {
    // If a live update arrives during a fallback GET, let it win and cancel the redundant request.
    const controller = new AbortController();
    const abort = () => controller.abort(requestSignal.reason);
    requestSignal?.throwIfAborted();
    requestSignal?.addEventListener("abort", abort, { once: true });
    try {
      const result = await Promise.race([
        jobsApi.item(jobId, token, { signal: controller.signal }).then((job) => ({ job, polled: true })),
        updates.wait(controller.signal, null).then((job) => ({ job, polled: false })),
      ]);
      return result.polled ? updates.acceptPoll(result.job) : result.job;
    } finally {
      controller.abort();
      requestSignal?.removeEventListener("abort", abort);
    }
  }

  async function run(requestSignal, restartDeadline) {
    const created = await submitJobRequest(createPath, token, {
      method: "POST",
      signal: requestSignal,
      body: body instanceof FormData ? body : JSON.stringify(body),
    });
    jobId = created?.id;
    // A transport can still deliver a receipt after the UI has given up.
    if (cancelOnExit && requestSignal.aborted) cancelKnownJob();
    requestSignal?.throwIfAborted();
    if (!jobId) throw new Error(startError);

    const updates = observeJobProgress(token, jobId, created);
    let lastProgress;
    const pollDeadline = cancelOnExit ? Infinity : Date.now() + deadlineMs;
    // Leave room for a REST check before even a short progress deadline. A healthy SSE
    // stream otherwise needs at most one status request per ten quiet seconds.
    const fallbackDelay = Math.max(1000, deadlineMs / 3);
    try {
      while (Date.now() < pollDeadline) {
        let job = await updates.wait(requestSignal, Math.min(fallbackDelay, pollDeadline - Date.now()));
        if (!job || (job.status === "completed" && isPageJobSummary(job))) {
          // A terminal event may precede the creation receipt. The App can retain
          // only a page summary by then, so recover the actual utility result once.
          job = await pollUntilEvent(updates, requestSignal);
        }
        requestSignal?.throwIfAborted();
        if (job.status === "completed") {
          if (isPageJobSummary(job)) continue;
          terminal = true;
          return resolveResult(job);
        }
        if (errorStatuses.has(job.status)) {
          terminal = true;
          // `error` carries the cause. The job's status line can be a generic "… failed."
          throw new Error(job.error || job.message || failureError);
        }
        if (restartDeadlineOnProgress) {
          const progress = reportedProgress(job);
          if (progress !== lastProgress) restartDeadline?.();
          lastProgress = progress;
        }
      }
      throw new Error(timeoutError);
    } finally {
      updates.close();
    }
  }

  if (!cancelOnExit) return run(signal);
  try {
    return await runWithJobDeadline(run, signal, deadlineMs, timeoutError);
  } catch (error) {
    if (jobId) cancelKnownJob();
    // No HTTP response leaves open whether the server committed the submission.
    else if (typeof error?.status !== "number") cancelBeforeReceipt?.(cancelRequestSignal()).catch(() => {});
    throw error;
  }
}
