// Actions whose code loads on first use (SW-F404: job, purge, training and prompt actions). A
// click starts the import and the action runs after it, so the work can outlive the test that
// started it: a test that unmounts and removes its stubs while one is in flight sees it finish
// against the real network, after the test environment is gone. The shared test teardown
// (testUtils/dom.js `unmountRoot`) waits for this work, and the test setup fails a test that
// ends with any still running. In the app this is only a set of pending promises.

const inFlight = new Map();

// Track `work` (the import and the action) under `name`. Returns a promise that settles as `work`
// does, so a caller that ignores a rejection still has it reported; the wait below never touches it.
export function trackLazyWork(name, work) {
  let finish;
  const settled = new Promise((resolve) => { finish = resolve; });
  inFlight.set(settled, name);
  return work.finally(() => {
    inFlight.delete(settled);
    finish();
  });
}

// The names of the work still running.
export function lazyWorkInFlight() {
  return [...inFlight.values()];
}

// Resolves once no tracked work is running, work that started meanwhile included.
export async function waitForLazyWork() {
  while (inFlight.size) {
    await Promise.all([...inFlight.keys()]);
    await Promise.resolve();
  }
}
