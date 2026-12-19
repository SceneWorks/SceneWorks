import { terminalStatuses } from "./jobTypes.js";
import { MAX_LISTED_JOBS } from "./constants.js";

export function sortNewest(a, b) {
  return b.createdAt.localeCompare(a.createdAt);
}

// Retain only a small newest-first result, preserving the input order when timestamps
// tie (the same order as a stable sort followed by a slice).
export function takeNewest(items, limit) {
  const newest = [];
  if (limit <= 0) return newest;
  for (const item of items) {
    if (newest.length === limit && sortNewest(item, newest[newest.length - 1]) >= 0) continue;
    const index = newest.findIndex((current) => sortNewest(item, current) < 0);
    if (index === -1) newest.push(item);
    else newest.splice(index, 0, item);
    if (newest.length > limit) newest.pop();
  }
  return newest;
}

export function sortOldest(a, b) {
  return a.createdAt.localeCompare(b.createdAt);
}

export function sortWorkers(a, b) {
  return `${a.gpuId}-${a.id}`.localeCompare(`${b.gpuId}-${b.id}`);
}

// sc-8860 (F-058): cap on retained *terminal* jobs (completed/failed/canceled/
// interrupted). Active/non-terminal jobs are NEVER dropped — only the count of
// finished jobs the client hangs onto is bounded so a long session can't grow the
// `jobs` array (and its per-SSE-tick copy) without limit.
//
// The retention cap is the server's page depth (MAX_LISTED_JOBS, mirrored from
// crates/sceneworks-core/src/jobs_store.rs) because the Queue's initial load is one
// `GET /api/v1/jobs` page: cap the client lower and it throws away rows the server just
// sent, so the Queue silently shows less history than 1000 again. The bound still does
// its job — a session that churns past that many finished jobs stops accumulating, and
// every studio's "remembered" run (buildLocalJobStack only ever remembers the
// most-recent runs) stays well inside it.
export const MAX_TERMINAL_JOBS = MAX_LISTED_JOBS;

export function jobFreshnessMs(job) {
  const timestamp = job?.updatedAt ?? job?.completedAt ?? job?.canceledAt ?? job?.startedAt ?? job?.createdAt;
  const parsed = Date.parse(timestamp ?? "");
  return Number.isFinite(parsed) ? parsed : 0;
}

export function jobRevision(job) {
  const revision = Number(job?.revision);
  return Number.isSafeInteger(revision) && revision >= 0 ? revision : null;
}

export function acceptsJobUpdate(items, job) {
  const current = items.find((item) => item.id === job.id);
  const currentRevision = jobRevision(current);
  const incomingRevision = jobRevision(job);
  if (
    current &&
    currentRevision !== null &&
    incomingRevision !== null &&
    currentRevision !== incomingRevision
  ) {
    // A durable revision establishes order even when the API host clock moves backward.
    return incomingRevision > currentRevision;
  }
  return !current || jobFreshnessMs(current) <= jobFreshnessMs(job);
}

// Insert `job` into a newest-first (`sortNewest`, i.e. createdAt-descending) list in
// O(n): drop any existing entry with the same id, then splice the job in at its
// createdAt-ordered position. Equivalent output to `[job, ...rest].sort(sortNewest)`
// but without re-sorting the whole array on every `job.updated` tick (F-058). The
// insertion point is derived straight from `sortNewest` so ties and edge cases (e.g.
// an in-flight entry whose createdAt sorts to the front) match the old behavior
// exactly: `job` lands before the first `item` for which sortNewest(job, item) <= 0.
export function insertNewest(items, job) {
  const next = [];
  let inserted = false;
  for (const item of items) {
    if (item.id === job.id) {
      continue; // replaced by `job`
    }
    if (!inserted && sortNewest(job, item) <= 0) {
      next.push(job);
      inserted = true;
    }
    next.push(item);
  }
  if (!inserted) {
    next.push(job);
  }
  return next;
}

// Prune the retained-terminal-jobs tail. Keeps EVERY active (non-terminal) job plus
// the newest `MAX_TERMINAL_JOBS` terminal ones. Expects a newest-first list (as
// produced by insertNewest / sortNewest) so the terminal jobs kept are the most
// recent by createdAt. Returns the same array reference when nothing is pruned so an
// unchanged tick doesn't allocate.
export function capTerminalJobs(items, max = MAX_TERMINAL_JOBS) {
  let terminalCount = 0;
  for (const item of items) {
    if (terminalStatuses.has(item.status)) {
      terminalCount += 1;
    }
  }
  if (terminalCount <= max) {
    return items;
  }
  const kept = [];
  let keptTerminal = 0;
  for (const item of items) {
    if (terminalStatuses.has(item.status)) {
      if (keptTerminal >= max) {
        continue;
      }
      keptTerminal += 1;
    }
    kept.push(item);
  }
  return kept;
}

// The canonical "a job just changed" state update (F-058): ordered insertion by
// createdAt (newest-first) followed by the terminal-jobs cap. Replaces the
// `[job, ...items.filter((i) => i.id !== job.id)].sort(sortNewest)` copy-sort that ran
// on every SSE `job.updated` and each enqueue across App.jsx and the data hooks.
export function upsertJobNewest(items, job) {
  if (!acceptsJobUpdate(items, job)) {
    return items;
  }
  return capTerminalJobs(insertNewest(items, job));
}
