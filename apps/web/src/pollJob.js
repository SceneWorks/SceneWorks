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

// Shared POST-a-job-then-poll-until-terminal runner (sc-8856). Five App.jsx callbacks
// (refinePrompt / magicPrompt / imageCaption / imageDescribe / compareFaceLikeness) all
// enqueue a worker job via a POST, then `while (Date.now() < deadline)` of
// `abortableDelay(1000)` + `GET /jobs/:id` until the job reaches a terminal status. This
// centralises that mechanism while keeping every per-caller variation explicit:
//   - createPath   : the enqueue endpoint (e.g. "/api/v1/prompts/refine").
//   - body         : the JSON body object to POST (stringified here).
//   - deadlineMs    : the caller's own poll deadline (180s for every current caller).
//   - resolveResult : (job) => value — invoked once the job is "completed"; each caller
//                     extracts + validates its own result field here and throws its own
//                     "empty result" error, so the completion semantics stay per-caller.
//   - startError / failureError / timeoutError : the caller's own messages for a missing
//                     job id, a failed/canceled/interrupted terminal state, and a deadline
//                     timeout respectively.
// Terminal-status handling ("completed" vs failed/canceled/interrupted) and the 1s poll
// interval are identical across all five callers, so they live here; everything that
// varied stays a parameter. Throws on any non-success path; the `signal` cancels both the
// POST/GET fetches and the inter-poll delay.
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
}) {
  signal?.throwIfAborted();
  const created = await submitJobRequest(createPath, token, {
    method: "POST",
    // Keep the enqueue receipt when the caller owns cancellation: if the user
    // closes mid-POST, we still need the ID to cancel the server-side job.
    signal: cancelOnExit ? undefined : signal,
    body: body instanceof FormData ? body : JSON.stringify(body),
  });
  const jobId = created?.id;
  if (!jobId) {
    throw new Error(startError);
  }
  let terminal = false;
  try {
    const deadline = Date.now() + deadlineMs;
    while (Date.now() < deadline) {
      await abortableDelay(1000, signal);
      const job = await jobsApi.item(jobId, token, { signal });
      if (job.status === "completed") {
        terminal = true;
        return resolveResult(job);
      }
      if (errorStatuses.has(job.status)) {
        terminal = true;
        // `error` carries the cause. The job's status line can be a generic "… failed."
        throw new Error(job.error || job.message || failureError);
      }
    }
    throw new Error(timeoutError);
  } finally {
    if (cancelOnExit && !terminal) {
      // Best effort: the job can settle between the last poll and cancellation.
      jobsApi.cancel(jobId, token, { method: "POST" }).catch(() => {});
    }
  }
}
