import { acceptsJobUpdate } from "./sorters.js";

// The App owns the authenticated SSE connection. Utility waiters observe its accepted job
// updates, scoped to the same token. Only active waiters and the current feed are retained.
const feeds = new Map();
const listeners = new Map();
const tokenKey = (token) => token ?? "";

export function registerJobProgressFeed(token, readJob) {
  const key = tokenKey(token);
  const feed = { connected: false, readJob };
  feeds.set(key, feed);
  function notify(job) {
    if (feeds.get(key) !== feed) return;
    for (const listener of listeners.get(key) ?? []) listener(job);
  }
  return {
    publish: notify,
    setConnected(connected) {
      if (feed.connected === connected) return;
      feed.connected = connected;
      // Wake a waiting REST fallback when the stream becomes unavailable.
      if (!connected) notify(null);
    },
    close() {
      if (feeds.get(key) === feed) {
        notify(null);
        feeds.delete(key);
      }
    },
  };
}

export function observeJobProgress(token, jobId, created) {
  const key = tokenKey(token);
  const subscribers = listeners.get(key) ?? new Set();
  listeners.set(key, subscribers);
  let pending = null;
  let current = created;
  let wake;
  function receive(job) {
    if (job) {
      if (job.id !== jobId || !acceptsJobUpdate([current], job)) return;
      current = job;
      pending = job;
    }
    wake?.();
  }
  subscribers.add(receive);
  receive(feeds.get(key)?.readJob(jobId));
  function take() {
    const job = pending;
    pending = null;
    return job;
  }
  return {
    acceptPoll(job) {
      // A terminal event can arrive during this REST request. Preserve the newer observation.
      if (acceptsJobUpdate([current], job)) current = job;
      const event = take();
      return event && acceptsJobUpdate([current], event) ? event : current;
    },
    wait(signal, maximumDelay) {
      signal?.throwIfAborted();
      if (pending) return Promise.resolve(take());
      const delay = maximumDelay === null ? null : Math.min(maximumDelay, feeds.get(key)?.connected ? 10_000 : 1000);
      return new Promise((resolve, reject) => {
        const finish = () => {
          cleanup();
          resolve(take());
        };
        const timer = delay === null ? null : window.setTimeout(finish, delay);
        const cleanup = () => {
          window.clearTimeout(timer);
          signal?.removeEventListener("abort", onAbort);
          wake = null;
        };
        const onAbort = () => {
          cleanup();
          reject(new DOMException("Aborted", "AbortError"));
        };
        wake = () => {
          if (pending || delay !== null) finish();
        };
        signal?.addEventListener("abort", onAbort, { once: true });
      });
    },
    close() {
      subscribers.delete(receive);
      if (subscribers.size === 0) listeners.delete(key);
    },
  };
}
