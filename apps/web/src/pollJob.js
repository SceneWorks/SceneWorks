import { submitJobRequest } from "./api/jobs.js";
import { jobsApi } from "./api/jobsResources.js";

import { errorStatuses } from "./jobTypes.js";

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

    let lastProgress;
    const pollDeadline = cancelOnExit ? Infinity : Date.now() + deadlineMs;
    while (Date.now() < pollDeadline) {
      await abortableDelay(1000, requestSignal);
      const job = await jobsApi.item(jobId, token, { signal: requestSignal });
      requestSignal?.throwIfAborted();
      if (job.status === "completed") {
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
