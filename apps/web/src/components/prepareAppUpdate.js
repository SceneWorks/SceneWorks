import { queueApi } from "../api/queueResources.js";
import { jobsApi } from "../api/jobsResources.js";
import { appConfirm } from "../appConfirm.jsx";

// The work check before an app update (useAppUpdate in AppVersion.jsx). It runs only once the user
// accepts an update, so it loads then instead of with the app shell.

// Re-read the global, uncapped queue: the visible jobs may be stale or project-filtered.
export async function prepareAppUpdate(token, confirmed = false, onCanceling = () => {}) {
  const queue = await queueApi.queue(token);
  if (!Array.isArray(queue?.activeJobs)) throw new Error("Unable to check work in progress.");
  if (!queue.activeJobs.length) return { proceed: true, confirmed };
  if (!confirmed) {
    confirmed = await appConfirm({
      title: "Update SceneWorks",
      message: "There are work items in progress. Are you sure you want to update now?",
      confirmLabel: "Update now",
      cancelLabel: "Cancel",
      tone: "danger",
    });
    if (!confirmed) return { proceed: false, confirmed: false };
  }
  onCanceling();
  // Re-read after confirmation and wait for workers to acknowledge cancellation.
  // Never terminate the app while a cancellation request has merely been queued.
  const requested = new Set();
  const deadline = Date.now() + 60_000;
  while (true) {
    const current = await queueApi.queue(token);
    if (!Array.isArray(current?.activeJobs)) throw new Error("Unable to check work in progress.");
    if (!current.activeJobs.length) break;
    if (Date.now() >= deadline) throw new Error("Work is still stopping. Please try updating again once it has stopped.");
    await Promise.all(current.activeJobs.filter((job) => !requested.has(job.id)).map(async (job) => {
      await jobsApi.cancel(job.id, token, { method: "POST" });
      requested.add(job.id);
    }));
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  return { proceed: true, confirmed };
}
