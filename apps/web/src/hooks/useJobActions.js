import { useAppDomainValue } from "../context/useAppDomainValue.js";
import { useMemo } from "react";
import { trackedLazyImport } from "../components/LazyScreen.jsx";
import { trackLazyWork } from "../lazyWork.js";

// The actions themselves (jobActions.js) load on the first one.
let actionsImport = null;

function importJobActions() {
  actionsImport ??= trackedLazyImport(() => import("./jobActions.js")).catch((error) => {
    // A failed chunk load is retried by the next action rather than remembered.
    actionsImport = null;
    throw error;
  });
  return actionsImport;
}

// What each action settles with when its code cannot load: the value it returns after any other
// failure. `jobAction` rethrows for continue-training, as it does for a failed request.
const LOAD_FAILURE_RESULTS = {
  jobAction: (error, _job, action) => {
    if (action === "continue-training") throw error;
  },
  clearCompletedJobs: () => undefined,
  cancelPendingJobs: () => undefined,
  cancelJobs: () => [],
  prioritizeJobs: () => false,
  clearJob: () => undefined,
};

// F-189: extracted from App along its existing concern boundary. Each action reports its own
// failures through `setError`, a chunk-load failure included.
export function useJobActions({
  token, setJobs, setError
}) {
  const actions = useMemo(() => {
    const deps = { token, setJobs, setError };
    return Object.fromEntries(Object.entries(LOAD_FAILURE_RESULTS).map(([name, onLoadFailure]) => [
      name,
      (...args) => trackLazyWork(`jobActions.${name}`, importJobActions().then((loaded) => loaded[name](deps, ...args), (error) => {
        setError(error.message);
        return onLoadFailure(error, ...args);
      })),
    ]));
  }, [setError, setJobs, token]);
  const context = useAppDomainValue(actions);
  return { ...context, context };
}
